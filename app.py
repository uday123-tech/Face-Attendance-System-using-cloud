import cv2
import os
import json
from flask import Flask, request, render_template, redirect, send_file, Response, url_for, jsonify
from datetime import date
from datetime import datetime
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
import joblib
from ftplib import FTP
from web3 import Web3
from web3 import HTTPProvider
import csv
import io
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from PIL import Image
import hashlib
from face_core.mail_service import upsert_user_contact, get_user_email, send_attendance_email

app = Flask(__name__)

# ========== DEFAULT ATTENDANCE TIME - CHANGE HERE ONLY ==========
# This is the reference time for "on time" vs "late". All displays and late calculation use this.
DEFAULT_ATTENDANCE_TIME = "10:00 AM"   # e.g. "9:00 AM", "10:30 AM"
DEFAULT_ATTENDANCE_HOUR_24 = 10        # 24h hour (10 = 10:00 AM, 9 = 9:00 AM, 14 = 2:00 PM)
# =================================================================

# Custom Jinja2 filter for time difference calculation
def time_diff_from_default(time_str):
    try:
        # Parse time string (assuming format like "09:15 AM" or "2:30 PM")
        time_obj = datetime.strptime(time_str.strip(), '%I:%M %p')
        
        # Define reference time (10:00 AM)
        reference_time = datetime.strptime('10:00 AM', '%I:%M %p')
        
        # Calculate difference in minutes
        diff_minutes = int((time_obj - reference_time).total_seconds() / 60)
        
        if diff_minutes <= 0:
            # Early or on-time
            abs_diff = abs(diff_minutes)
            hours = abs_diff // 60
            minutes = abs_diff % 60
            
            if hours > 0:
                return f"{hours}h {minutes}m early"
            else:
                return f"{minutes}m early"
        else:
            # Late
            hours = diff_minutes // 60
            minutes = diff_minutes % 60
            
            if hours > 0:
                return f"{hours}h {minutes}m late"
            else:
                return f"{minutes}m late"
    except:
        return "0m"

# Register the filter
app.jinja_env.filters['time_diff_from_default'] = time_diff_from_default


def _parse_time_to_minutes(time_str):
    """Parse time string (24h HH:MM:SS or HH:MM, or 12h with AM/PM) to minutes since midnight. Returns None on failure."""
    if not time_str or not isinstance(time_str, str):
        return None
    s = time_str.strip()
    for fmt in ('%H:%M:%S', '%H:%M', '%I:%M %p', '%I:%M:%S %p'):
        try:
            t = datetime.strptime(s, fmt)
            return t.hour * 60 + t.minute
        except (ValueError, TypeError):
            continue
    return None


def format_time_diff_from_default(time_str):
    """Return string like '2h 15m from 10:00 AM', '33m from 10:00 AM', or '0m from 10:00 AM'. Uses default 10:00 AM and local time."""
    ref_minutes = DEFAULT_ATTENDANCE_HOUR_24 * 60  # 10:00 AM = 600 minutes
    check_minutes = _parse_time_to_minutes(time_str)
    if check_minutes is None:
        return "0m from " + DEFAULT_ATTENDANCE_TIME
    diff = check_minutes - ref_minutes
    if diff > 0:
        h, m = divmod(diff, 60)
        if h > 0:
            return "{}h {}m from {}".format(h, m, DEFAULT_ATTENDANCE_TIME)
        return "{}m from {}".format(m, DEFAULT_ATTENDANCE_TIME)
    if diff == 0:
        return "0m from " + DEFAULT_ATTENDANCE_TIME
    abs_diff = abs(diff)
    h, m = divmod(abs_diff, 60)
    if h > 0:
        return "{}h {}m from {}".format(h, m, DEFAULT_ATTENDANCE_TIME)
    return "{}m from {}".format(m, DEFAULT_ATTENDANCE_TIME)


app.jinja_env.filters['time_diff_from_default'] = format_time_diff_from_default

# Initialize global variables
datetoday = datetime.now().strftime("%Y-%m-%d")
datetoday2 = datetime.now().strftime("%d-%B-%Y")

global username, usersList, attendanceList
global contract, web3
username = ""
usersList = []
attendanceList = []
contract = None
web3 = None

face_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
try:
    cap = cv2.VideoCapture(1)
except:
    cap = cv2.VideoCapture(0)

if not os.path.isdir('Attendance'):
    os.makedirs('Attendance')
if not os.path.isdir('static'):
    os.makedirs('static')
if not os.path.isdir('static/faces'):
    os.makedirs('static/faces')


def _compute_late_status(time_str):
    """Return 'Yes' if time is after default attendance time, else 'No'."""
    ref_minutes = DEFAULT_ATTENDANCE_HOUR_24 * 60
    check_minutes = _parse_time_to_minutes(time_str)
    if check_minutes is not None and check_minutes > ref_minutes:
        return 'Yes'
    return 'No'


def _compute_late_info(time_str, late_status=None):
    """Return display text like: 'LATE 5h 16m from 10:00 AM'."""
    status = late_status if late_status in ('Yes', 'No') else _compute_late_status(time_str)
    label = 'LATE' if status == 'Yes' else 'ON TIME'
    return f"{label} {format_time_diff_from_default(time_str)}"


def ensure_attendance_csv_schema(file_path):
    """
    Ensure attendance CSV has columns: Name,Roll,Time,Late,LateInfo.
    If an older file exists without Late, add it and backfill values.
    """
    expected_cols = ['Name', 'Roll', 'Time', 'Late', 'LateInfo']
    if not os.path.exists(file_path):
        pd.DataFrame(columns=expected_cols).to_csv(file_path, index=False)
        return

    try:
        df = pd.read_csv(file_path)
    except pd.errors.EmptyDataError:
        pd.DataFrame(columns=expected_cols).to_csv(file_path, index=False)
        return

    changed = False

    for col in ['Name', 'Roll', 'Time']:
        if col not in df.columns:
            df[col] = ''
            changed = True

    if 'Late' not in df.columns:
        df['Late'] = df['Time'].apply(_compute_late_status)
        changed = True

    if 'LateInfo' not in df.columns:
        df['LateInfo'] = df.apply(lambda r: _compute_late_info(r.get('Time', ''), r.get('Late', 'No')), axis=1)
        changed = True

    # Normalize Late values and order columns
    df['Late'] = df['Late'].fillna('No').astype(str).str.strip().str.title().replace({'Y': 'Yes', 'N': 'No'})
    df['Late'] = df['Late'].apply(lambda v: 'Yes' if v == 'Yes' else 'No')
    df['LateInfo'] = df.apply(lambda r: _compute_late_info(r.get('Time', ''), r.get('Late', 'No')), axis=1)
    df = df[expected_cols]

    if changed:
        df.to_csv(file_path, index=False)


attendance_file_path = f'Attendance/Attendance-{datetoday}.csv'
ensure_attendance_csv_schema(attendance_file_path)
contacts_file_path = os.path.join('Attendance', 'user_contacts.csv')


def getContract():
    global contract, web3
    blockchain_address = 'http://127.0.0.1:9545'
    web3 = Web3(HTTPProvider(blockchain_address))
    web3.eth.default_account = web3.eth.accounts[0]
    base_dir = os.path.dirname(os.path.abspath(__file__))
    deployed_contract_address = '0x18D2f8B41112E556db29De6f5cCbEE9187d40A5a'
    compiled_contract_path = None
    for name in ('Attendence.json', 'Attendance.json'):
        path = os.path.join(base_dir, name)
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            compiled_contract_path = path
            break
    if compiled_contract_path is None:
        for name in ('Attendence.json', 'Attendance.json'):
            path = os.path.join(os.getcwd(), name)
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                compiled_contract_path = path
                break
    if compiled_contract_path is None:
        raise FileNotFoundError(
            'Contract JSON not found. Put Attendence.json or Attendance.json (non-empty) in: %r or %r'
            % (base_dir, os.getcwd())
        )
    with open(compiled_contract_path, 'r', encoding='utf-8-sig') as file:
        contract_json = json.load(file)
        contract_abi = contract_json['abi']
    file.close()
    contract = web3.eth.contract(address=deployed_contract_address, abi=contract_abi)


getContract()


def _safe_contract_call(call_fn, default=None, label="contract-call"):
    """
    Execute a contract call safely.
    If the first call fails (e.g., transient Ganache state issue), re-init contract once and retry.
    """
    try:
        return call_fn()
    except Exception as first_exc:
        print(f"{label} failed: {first_exc}")
        try:
            getContract()
            return call_fn()
        except Exception as second_exc:
            print(f"{label} failed after reconnect: {second_exc}")
            return default


def getUsersList():
    global usersList, contract
    previous_users = list(usersList)
    count = _safe_contract_call(
        lambda: contract.functions.userCount().call(),
        default=None,
        label="userCount()"
    )

    if count is None:
        usersList = previous_users
        return usersList

    fresh_users = []
    for i in range(0, count):
        user_row = _safe_contract_call(
            lambda idx=i: contract.functions.getUserByIndex(idx).call(),
            default=None,
            label=f"getUserByIndex({i})"
        )
        if not user_row or len(user_row) < 4:
            continue
        name = user_row[0]
        roll = user_row[1]
        registered_at = user_row[2]
        exists = user_row[3]
        fresh_users.append([name, roll, registered_at, exists])

    usersList = fresh_users
    return usersList


def getAttendanceList():
    global attendanceList, contract
    previous_attendance = list(attendanceList)
    count = _safe_contract_call(
        lambda: contract.functions.attendanceCount().call(),
        default=None,
        label="attendanceCount()"
    )

    if count is None:
        attendanceList = previous_attendance
        return attendanceList

    fresh_attendance = []
    for i in range(0, count):
        att_row = _safe_contract_call(
            lambda idx=i: contract.functions.getAttendanceByIndex(idx).call(),
            default=None,
            label=f"getAttendanceByIndex({i})"
        )
        if not att_row or len(att_row) < 6:
            continue
        name = att_row[0]
        roll = att_row[1]
        attendance_date = att_row[2]
        attendance_time = att_row[3]
        marked_at = att_row[4]
        marked_by = att_row[5]
        fresh_attendance.append([name, roll, attendance_date, attendance_time, marked_at, marked_by])

    attendanceList = fresh_attendance
    return attendanceList


getUsersList()
getAttendanceList()


def is_registered(roll):
    return contract.functions.isRegistered(str(roll)).call()


def register_user(name, roll):
    tx_hash = contract.functions.registerUser(str(name), str(roll)).transact({'from': web3.eth.accounts[0]})
    web3.eth.waitForTransactionReceipt(tx_hash)
    return tx_hash


def _auth_roll(username_value):
    return f"auth:{str(username_value).strip()}"


def _encode_auth_payload(username_value, fullname, email, mobile, password):
    payload = {
        "username": str(username_value).strip(),
        "fullname": str(fullname).strip(),
        "email": str(email).strip(),
        "mobile": str(mobile).strip(),
        "password": str(password),
    }
    return json.dumps(payload, separators=(",", ":"))


def _decode_auth_payload(raw_value):
    try:
        out = json.loads(raw_value)
        return out
    except (json.JSONDecodeError, TypeError, ValueError):
        # Return default structure if JSON parsing fails
        return {
            "username": "",
            "fullname": "",
            "email": "",
            "mobile": "",
            "password": ""
        }


def has_marked_attendance(roll, attendance_date):
    return contract.functions.hasMarkedAttendance(str(roll), str(attendance_date)).call()


def mark_user_attendance(roll, attendance_date, attendance_time):
    tx_hash = contract.functions.markAttendance(
        str(roll),
        str(attendance_date),
        str(attendance_time),
    ).transact({'from': web3.eth.accounts[0]})
    web3.eth.waitForTransactionReceipt(tx_hash)
    return tx_hash




def totalreg():
    getUsersList()
    return len([u for u in usersList if _is_face_user_roll(u[1])])


def _is_face_user_roll(roll_value):
    r = str(roll_value).strip().lower()
    if not r:
        return False
    if r.startswith('auth:'):
        return False
    if r == 'admin':
        return False
    return True


def _get_registered_face_rolls():
    getUsersList()
    return {str(u[1]).strip() for u in usersList if _is_face_user_roll(u[1])}

def extract_faces(img):
    if img != []:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        face_points = face_detector.detectMultiScale(gray, 1.3, 5)
        return face_points
    else:
        return []

def identify_face(facearray):
    model = joblib.load('static/face_recognition_model.pkl')
    return model.predict(facearray)

def train_model():
    faces = []
    labels = []
    userlist = os.listdir('static/faces')
    for user in userlist:
        for imgname in os.listdir(f'static/faces/{user}'):
            img = cv2.imread(f'static/faces/{user}/{imgname}')
            resized_face = cv2.resize(img, (50, 50))
            faces.append(resized_face.ravel())
            labels.append(user)
    faces = np.array(faces)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(faces, labels)
    joblib.dump(knn, 'static/face_recognition_model.pkl')

def extract_attendance():
    ensure_attendance_csv_schema(f'Attendance/Attendance-{datetoday}.csv')
    df = pd.read_csv(f'Attendance/Attendance-{datetoday}.csv')
    names = df['Name']
    rolls = df['Roll']
    times = df['Time']
    l = len(df)
    
    # Read persisted late status if available; fallback to computed
    if 'Late' in df.columns:
        late_times = df['Late'].fillna('No').astype(str).str.strip().str.title()
        late_times = ['Yes' if v == 'Yes' else 'No' for v in late_times]
    else:
        late_times = [_compute_late_status(time_str) for time_str in times]
    
    return names, rolls, times, l, late_times



def drivehqf():
    try:
        # Connect to DriveHQ FTP server
        ftp = FTP('ftp.drivehq.com')
        ftp.login("truprojects1129", "Projects@1302")
        local_file_path = f"Attendance/Attendance-{datetoday}.csv"
        remote_file_path=f"Attendance-{datetoday}.csv"
        # Change directory to the target directory on DriveHQ
        ftp.cwd('/')

        # Open the local file
        with open(local_file_path, 'rb') as file:
            # Upload the file to DriveHQ
            ftp.storbinary(f'STOR {remote_file_path}', file)
            print(f"File {local_file_path} uploaded successfully to {remote_file_path} on DriveHQ")
        
        # Close the FTP connection
        ftp.quit()
    except Exception as e:
        print(f"An error occurred: {str(e)}")

def add_attendance(name):
    try:
        username, userid = str(name).rsplit('_', 1)
    except ValueError:
        print(f"Invalid face label format: {name}")
        return False

    username = str(username).strip()
    userid = str(userid).strip()
    if not username or not userid:
        print(f"Invalid parsed username/userid from label: {name}")
        return False

    current_time = datetime.now().strftime("%H:%M:%S")
    late_status = _compute_late_status(current_time)
    late_info = _compute_late_info(current_time, late_status)

    ensure_attendance_csv_schema(f'Attendance/Attendance-{datetoday}.csv')
    df = pd.read_csv(f'Attendance/Attendance-{datetoday}.csv')
    if str(userid) not in list(df['Roll']):
        with open(f'Attendance/Attendance-{datetoday}.csv', 'a') as f:
            f.write(f'\n{username},{userid},{current_time},{late_status},{late_info}')
        print(f"Attendance added for {username} - {userid} at {current_time}")
        recipient_email = get_user_email(contacts_file_path, userid)
        if recipient_email:
            late_diff = format_time_diff_from_default(current_time)
            is_late = (late_status == 'Yes')
            sent, mail_msg = send_attendance_email(
                recipient_email=recipient_email,
                recipient_name=username,
                recipient_roll=userid,
                attendance_date=datetoday2,
                attendance_time=current_time,
                reference_time=DEFAULT_ATTENDANCE_TIME,
                late_diff=late_diff,
                is_late=is_late
            )
            print(f"Email status for {userid}: {mail_msg}" if sent else f"Email failed for {userid}: {mail_msg}")
        else:
            print(f"No registered email found for {userid}; skipping email notification.")
        return True
    return False


@app.route('/index')
def index():
    names, rolls, times, l, late_times = extract_attendance()
    mess = request.args.get('mess', '')
    return render_template('index.html', 
                      names=names, 
                      rolls=rolls, 
                      times=times, 
                      l=l, 
                      late_times=late_times, 
                      totalreg=totalreg(),
                      datetoday2=datetoday2,
                      mess=mess,
                      default_attendance_time=DEFAULT_ATTENDANCE_TIME,
                      default_attendance_hour_24=DEFAULT_ATTENDANCE_HOUR_24)

@app.route('/update-time', methods=['POST'])
def update_time():
    global DEFAULT_ATTENDANCE_TIME, DEFAULT_ATTENDANCE_HOUR_24
    
    try:
        data = request.get_json()
        new_time = data.get('time', '10:00')
        
        # Parse the time (format: "10:00" or "14:30")
        if ':' in new_time:
            hour_24 = int(new_time.split(':')[0])
            minute = int(new_time.split(':')[1])
            
            # Convert to 12-hour format
            if hour_24 == 0:
                hour_12 = 12
                period = 'AM'
            elif hour_24 < 12:
                hour_12 = hour_24
                period = 'AM'
            elif hour_24 == 12:
                hour_12 = 12
                period = 'PM'
            else:
                hour_12 = hour_24 - 12
                period = 'PM'
            
            # Update global variables
            DEFAULT_ATTENDANCE_HOUR_24 = hour_24
            DEFAULT_ATTENDANCE_TIME = f"{hour_12}:{minute:02d} {period}"
            
            return jsonify({
                'success': True,
                'message': 'Time updated successfully',
                'new_time': DEFAULT_ATTENDANCE_TIME
            })
        else:
            return jsonify({
                'success': False,
                'message': 'Invalid time format'
            })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error updating time: {str(e)}'
        })

@app.route('/start', methods=['GET'])
def start():
    ATTENDANCE_MARKED = False
    if 'face_recognition_model.pkl' not in os.listdir('static'):
        print("Face not in the database, need to register")
        return redirect(url_for('index', mess='This face is not registered with us, kindly register yourself first'))

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return redirect(url_for('index', mess='Could not open camera. Check if it is in use or connected.'))

    try:
        last_identified = []
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Camera read failed, skipping frame")
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

            identified_in_frame = []
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                face = cv2.resize(frame[y:y+h, x:x+w], (50, 50))
                identified_person = identify_face(face.reshape(1, -1))[0]
                cv2.putText(frame, f'{identified_person}', (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 20), 2)
                identified_in_frame.append(identified_person)
            if identified_in_frame:
                last_identified = list(identified_in_frame)

            cv2.imshow('Attendance Check, press "a" = mark all, "q" = exit', frame)
            key = cv2.waitKey(1) & 0xFF
            persons_to_mark = identified_in_frame if identified_in_frame else last_identified
            persons_to_mark = list(dict.fromkeys(persons_to_mark))
            if key == ord('a') and persons_to_mark:
                try:
                    df_today = pd.read_csv(f'Attendance/Attendance-{datetoday}.csv')
                    today_rolls = list(df_today['Roll'].astype(str))
                except (FileNotFoundError, KeyError, pd.errors.EmptyDataError):
                    today_rolls = []
                to_add = [p for p in persons_to_mark if p.split('_')[-1] not in today_rolls]
                already_marked = [p for p in persons_to_mark if p.split('_')[-1] in today_rolls]
                if already_marked:
                    print(f"Already marked today (skipped): {already_marked}")
                if to_add:
                    current_time_ = datetime.now().strftime("%H:%M:%S")
                    print(f"Marking attendance for: {to_add}")
                    for person in to_add:
                        try:
                            marked = add_attendance(person)
                            if marked:
                                print(f"Attendance marked for {person}, at {current_time_}")
                            else:
                                print(f"Attendance skipped for {person} (already marked or invalid label).")
                        except Exception as exc:
                            print(f"Failed to mark attendance for {person}: {exc}")
                    ATTENDANCE_MARKED = True
                break
            if key == ord('q'):
                break
    except Exception as e:
        print(f"Camera/attendance error: {e}")
        return redirect(url_for('index', mess='Camera error. Try closing other apps using the camera, then try again.'))
    finally:
        cap.release()
        cv2.destroyAllWindows()

    names, rolls, times, l, late_times = extract_attendance()
    if ATTENDANCE_MARKED:
        MESSAGE = 'Attendance taken successfully'
    else:
        MESSAGE = 'Attendance not marked. (Each user can mark only once per day.)'
    print("Attendance registered" if ATTENDANCE_MARKED else "Attendance not marked")
    return redirect(url_for('index', mess=MESSAGE))


@app.route('/add',methods=['GET','POST'])
def add():
    if request.method == 'POST':
        # Handle form submission
        newusername = request.form['newusername']
        newuserid = request.form['newuserid']
        useremail = request.form.get('useremail', '').strip()
        if not useremail:
            return redirect(url_for('add', mess='Email is required to send attendance notifications.'))

        # Save contact immediately from Add User form
        upsert_user_contact(contacts_file_path, newuserid, newusername, useremail)
        print(f"Saved contact email for {newuserid}: {useremail}")

        userimagefolder = 'static/faces/'+newusername+'_'+str(newuserid)
        if not os.path.isdir(userimagefolder):
            os.makedirs(userimagefolder)
        cap = cv2.VideoCapture(0)
        i,j = 0,0
        while 1:
            _,frame = cap.read()
            faces = extract_faces(frame)
            for (x,y,w,h) in faces:
                cv2.rectangle(frame,(x, y), (x+w, y+h), (255, 0, 20), 2)
                cv2.putText(frame,f'Images Captured: {i}/50',(30,30),cv2.FONT_HERSHEY_SIMPLEX,1,(255, 0, 20),2,cv2.LINE_AA)
                if j%10==0:
                    name = newusername+'_'+str(i)+'.jpg'
                    cv2.imwrite(userimagefolder+'/'+name,frame[y:y+h,x:x+w])
                    i+=1
                j+=1
            if j==500:
                break
            cv2.imshow('Adding new User',frame)
            if cv2.waitKey(1)==27:
                break
        cap.release()
        cv2.destroyAllWindows()
        print('Training Model')
        train_model()
        count = contract.functions.userCount().call()
        status = "none"
        for i in range(0, count):
            roll1 = contract.functions.getUserByIndex(i).call()[1]
            if str(newuserid) == roll1:
                status = "exists"
                break
        if status == "none":
            msg = contract.functions.registerUser(newusername, str(newuserid)).transact({'from': web3.eth.accounts[0]})
            web3.eth.waitForTransactionReceipt(msg)
            getUsersList()

        names, rolls, times, l, late_times = extract_attendance()
        MESSAGE = 'User added successfully'
        print("message changed")
        return redirect(url_for('index', mess=MESSAGE))
    else:
        # Handle GET request - show the add user form
        mess = request.args.get('mess', '')
        return render_template('add_user.html', totalreg=totalreg(), datetoday2=datetoday2, mess=mess)
    


@app.route("/signup")
def signup():

    username = request.args.get('user', '').strip()
    fullname = request.args.get('name', '').strip()
    email = request.args.get('email', '').strip()
    mobile = request.args.get('mobile', '').strip()
    password = request.args.get('password', '')

    if username == "" or fullname == "" or email == "" or mobile == "" or password == "":
        return render_template("signup.html", message="All fields are required.", message_type="error")

    roll = _auth_roll(username)
    count = contract.functions.userCount().call()
    status = "none"
    for i in range(0, count):
        roll1 = contract.functions.getUserByIndex(i).call()[1]
        if roll == roll1:
            status = "exists"
            break
    if status == "exists":
        return render_template("signup.html", message="Username already exists.", message_type="error")
    payload = _encode_auth_payload(username, fullname, email, mobile, password)
    msg = contract.functions.registerUser(payload, roll).transact({'from': web3.eth.accounts[0]})
    web3.eth.waitForTransactionReceipt(msg)
    getUsersList()
    return render_template("signin.html", message="Signup successful. Please login.", message_type="success")

@app.route("/signin")
def signin():
    mail1 = request.args.get('user', '').strip()
    password1 = request.args.get('password', '')
    status = "none"
    for i in range(len(usersList)):
        ulist = usersList[i]
        payload_str = ulist[0]
        roll_val = ulist[1]
        payload = _decode_auth_payload(payload_str)
        pass_val = payload.get("password", "")
        if _auth_roll(mail1) == roll_val and pass_val == password1:
            status = "success"
            break
    if status == "success":
        names, rolls, times, l, late_times = extract_attendance()
        return render_template('index.html', names=names, rolls=rolls, times=times, l=l, late_times=late_times, totalreg=totalreg(),
                               datetoday2=datetoday2, mess='Login successful', default_attendance_time=DEFAULT_ATTENDANCE_TIME, default_attendance_hour_24=DEFAULT_ATTENDANCE_HOUR_24)
    return render_template("signin.html", message="Invalid username or password.", message_type="error")

@app.route('/analytics')
def analytics():
    # Get attendance data for analytics
    names, rolls, times, l, late_times = extract_attendance()
    registered_face_rolls = _get_registered_face_rolls()

    # Calculate analytics data (exclude auth/admin users)
    total_users = len(registered_face_rolls)
    today_indices = [i for i, roll in enumerate(rolls) if str(roll).strip() in registered_face_rolls]
    present_today = len(today_indices)
    late_today = sum(1 for i in today_indices if late_times[i] == 'Yes') if late_times else 0
    on_time_today = sum(1 for i in today_indices if late_times[i] == 'No') if late_times else 0
    
    # Calculate attendance rate
    attendance_rate = (present_today / total_users * 100) if total_users > 0 else 0
    
    # Calculate late rate
    late_rate = (late_today / present_today * 100) if present_today > 0 else 0

    # Build trend data from available attendance files only
    trend_labels = []
    trend_present = []
    trend_late = []
    attendance_dir = 'Attendance'
    attendance_files = []

    try:
        attendance_files = [
            f for f in os.listdir(attendance_dir)
            if f.startswith('Attendance-') and f.endswith('.csv')
        ]
    except OSError:
        attendance_files = []

    def _attendance_file_sort_key(filename):
        date_part = filename[len('Attendance-'):-4]
        try:
            return datetime.strptime(date_part, '%Y-%m-%d')
        except ValueError:
            return datetime.min

    for filename in sorted(attendance_files, key=_attendance_file_sort_key):
        date_part = filename[len('Attendance-'):-4]
        try:
            file_date = datetime.strptime(date_part, '%Y-%m-%d')
        except ValueError:
            continue

        file_path = os.path.join(attendance_dir, filename)
        try:
            df = pd.read_csv(file_path)
        except (FileNotFoundError, pd.errors.EmptyDataError):
            continue

        if 'Roll' not in df.columns:
            continue

        filtered_df = df.copy()
        filtered_df['Roll'] = filtered_df['Roll'].astype(str).str.strip()
        filtered_df = filtered_df[filtered_df['Roll'].isin(registered_face_rolls)]

        present_count = len(filtered_df)
        if 'Late' in filtered_df.columns:
            late_count = filtered_df['Late'].fillna('No').astype(str).str.strip().str.title().eq('Yes').sum()
        elif 'Time' in filtered_df.columns:
            late_count = filtered_df['Time'].fillna('').astype(str).apply(_compute_late_status).eq('Yes').sum()
        else:
            late_count = 0

        trend_labels.append(file_date.strftime('%Y-%m-%d'))
        trend_present.append(int(present_count))
        trend_late.append(int(late_count))
    
    return render_template('analytics.html', 
                      names=names, 
                      rolls=rolls, 
                      times=times, 
                      l=present_today, 
                      late_times=late_times,
                      total_users=total_users,
                      present_today=present_today,
                      late_today=late_today,
                      on_time_today=on_time_today,
                      attendance_rate=round(attendance_rate, 1),
                      late_rate=round(late_rate, 1),
                      trend_labels=trend_labels,
                      trend_present=trend_present,
                      trend_late=trend_late,
                      datetoday2=datetoday2)

@app.route('/history')
def history():
    # Get attendance data for history
    names, rolls, times, l, late_times = extract_attendance()
    
    return render_template('history.html', 
                      names=names, 
                      rolls=rolls, 
                      times=times, 
                      l=l, 
                      late_times=late_times,
                      datetoday2=datetoday2)

@app.route('/users')
def users():
    # Get user data and attendance data
    total_users = totalreg()
    names, rolls, times, l, late_times = extract_attendance()
    
    # Calculate real attendance percentage for each user
    user_attendance = {}
    attendance_files = [f for f in os.listdir('Attendance') if f.endswith('.csv')]
    
    for i in range(l):
        user_name = names[i]
        user_id = rolls[i]
        
        # Calculate real attendance from historical data
        total_days = 0
        present_days = 0
        
        for filename in attendance_files:
            try:
                df = pd.read_csv(f'Attendance/{filename}')
                if user_id in df['Roll'].values:
                    total_days += 1
                    present_days += 1
            except (FileNotFoundError, pd.errors.EmptyDataError, KeyError):
                continue
        
        # Calculate attendance percentage
        if total_days > 0:
            attendance_percentage = round((present_days / total_days) * 100, 1)
        else:
            attendance_percentage = 0  # New user with no attendance data
        
        user_attendance[user_name] = {
            'id': user_id,
            'attendance_percentage': attendance_percentage,
            'status': 'On Time' if late_times[i] == 'No' else 'Late',
            'time': times[i]
        }
    
    return render_template('users.html', 
                      total_users=total_users,
                      datetoday2=datetoday2,
                      user_attendance=user_attendance,
                      names=names,
                      rolls=rolls,
                      times=times,
                      l=l,
                      late_times=late_times)

@app.route('/admin-login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        username = request.form.get('username', '')
        password = request.form.get('password', '')
        
        if username == 'admin' and password == 'admin':
            return redirect('/admin')
        else:
            return render_template('admin_login.html', error='Invalid credentials')
    else:
        return render_template('admin_login.html')

@app.route('/admin')
def admin():
    # Get attendance data with late status
    names, rolls, times, l, late_times = extract_attendance()
    registered_face_rolls = _get_registered_face_rolls()

    # Calculate statistics (exclude auth/admin users)
    total_users = len(registered_face_rolls)
    today_indices = [i for i, roll in enumerate(rolls) if str(roll).strip() in registered_face_rolls]
    present_today = len(today_indices)
    late_today = sum(1 for i in today_indices if late_times[i] == 'Yes') if late_times else 0
    on_time_today = sum(1 for i in today_indices if late_times[i] == 'No') if late_times else 0
    
    # Calculate attendance rate
    attendance_rate = (present_today / total_users * 100) if total_users > 0 else 0
    
    # Calculate late rate
    late_rate = (late_today / present_today * 100) if present_today > 0 else 0
    
    return render_template('admin.html', 
                      names=names, 
                      rolls=rolls, 
                      times=times, 
                      l=l, 
                      late_times=late_times,
                      total_users=total_users,
                      present_today=present_today,
                      late_today=late_today,
                      on_time_today=on_time_today,
                      attendance_rate=round(attendance_rate, 1),
                      late_rate=round(late_rate, 1),
                      datetoday2=datetoday2)

@app.route('/')
def home():
	return render_template('home.html')

@app.route('/logon')
def logon():
	return render_template('signup.html')

@app.route('/login')
def login():
	return render_template('signin.html')

if __name__ == '__main__':
    app.run(debug=True,port=5000)
