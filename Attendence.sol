pragma solidity >= 0.8.11 <= 0.8.11;

contract Attendance {
    address public admin;

    struct User {
        string name;
        string roll;
        uint256 registeredAt;
        bool exists;
    }

    struct Attendance {
        string name;
        string roll;
        string attendanceDate;
        string attendanceTime;
        uint256 markedAt;
        address markedBy;
    }

    uint256 public userCount;
    uint256 public attendanceCount;

    mapping(string => User) private userByRoll;
    mapping(uint256 => string) private rollByIndex;
    mapping(uint256 => Attendance) private attendanceByIndex;
    mapping(bytes32 => bool) private attendanceMarkedForDay;

    event UserRegistered(string indexed roll, string name, uint256 indexed index);
    event UserUpdated(string indexed roll, string newName);
    event AttendanceMarked(
        string indexed roll,
        string name,
        string attendanceDate,
        string attendanceTime,
        uint256 indexed index
    );

    modifier onlyAdmin() {
        require(msg.sender == admin, "Only admin can call this function");
        _;
    }

    constructor() {
        admin = msg.sender;
    }

    function registerUser(string memory name, string memory roll) public onlyAdmin {
        require(bytes(name).length > 0, "Name is required");
        require(bytes(roll).length > 0, "Roll is required");
        require(!userByRoll[roll].exists, "User already registered");

        userByRoll[roll] = User({
            name: name,
            roll: roll,
            registeredAt: block.timestamp,
            exists: true
        });

        rollByIndex[userCount] = roll;
        emit UserRegistered(roll, name, userCount);
        userCount++;
    }

    function updateUserName(string memory roll, string memory newName) public onlyAdmin {
        require(userByRoll[roll].exists, "User not found");
        require(bytes(newName).length > 0, "Name is required");

        userByRoll[roll].name = newName;
        emit UserUpdated(roll, newName);
    }

    function markAttendance(
        string memory roll,
        string memory attendanceDate,
        string memory attendanceTime
    ) public onlyAdmin {
        require(userByRoll[roll].exists, "User not found");
        require(bytes(attendanceDate).length > 0, "Date is required");
        require(bytes(attendanceTime).length > 0, "Time is required");

        bytes32 dailyKey = keccak256(abi.encodePacked(roll, attendanceDate));
        require(!attendanceMarkedForDay[dailyKey], "Attendance already marked for this date");

        User memory user = userByRoll[roll];
        attendanceByIndex[attendanceCount] = Attendance({
            name: user.name,
            roll: user.roll,
            attendanceDate: attendanceDate,
            attendanceTime: attendanceTime,
            markedAt: block.timestamp,
            markedBy: msg.sender
        });

        attendanceMarkedForDay[dailyKey] = true;
        emit AttendanceMarked(roll, user.name, attendanceDate, attendanceTime, attendanceCount);
        attendanceCount++;
    }

    function isRegistered(string memory roll) public view returns (bool) {
        return userByRoll[roll].exists;
    }

    function hasMarkedAttendance(string memory roll, string memory attendanceDate) public view returns (bool) {
        return attendanceMarkedForDay[keccak256(abi.encodePacked(roll, attendanceDate))];
    }

    function getUserByRoll(string memory roll)
        public
        view
        returns (
            string memory name,
            string memory userRoll,
            uint256 registeredAt,
            bool exists
        )
    {
        User memory user = userByRoll[roll];
        return (user.name, user.roll, user.registeredAt, user.exists);
    }

    function getUserByIndex(uint256 index)
        public
        view
        returns (
            string memory name,
            string memory roll,
            uint256 registeredAt,
            bool exists
        )
    {
        require(index < userCount, "Invalid user index");
        User memory user = userByRoll[rollByIndex[index]];
        return (user.name, user.roll, user.registeredAt, user.exists);
    }

    function getAttendanceByIndex(uint256 index)
        public
        view
        returns (
            string memory name,
            string memory roll,
            string memory attendanceDate,
            string memory attendanceTime,
            uint256 markedAt,
            address markedBy
        )
    {
        require(index < attendanceCount, "Invalid attendance index");
        Attendance memory entry = attendanceByIndex[index];
        return (
            entry.name,
            entry.roll,
            entry.attendanceDate,
            entry.attendanceTime,
            entry.markedAt,
            entry.markedBy
        );
    }

    function transferAdmin(address newAdmin) public onlyAdmin {
        require(newAdmin != address(0), "Invalid admin address");
        admin = newAdmin;
    }
}
