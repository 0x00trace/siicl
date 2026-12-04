"""Network, socket and account services. siicl has no network: requests for a connection fail."""

from __future__ import annotations

import struct
from collections import deque
from dataclasses import dataclass, field

from siicl.kernel import Event
from siicl.services.applet import USER_ID
from siicl.services.base import Call, Service, command, service, stub

NIFM_REQUEST_STATE_FREE = 1
RESULT_NO_NETWORK = (1111 << 9) | 110  # nifm module (110): network communication disabled
USER_NICKNAME = b"siicl"

# The errno values bsd answers after the -1 of a failed call.
BSD_EBADF = 9
BSD_EAGAIN = 11
BSD_EINVAL = 22
EVENTFD_MAX = 0xFFFF_FFFF_FFFF_FFFE  # the largest value an event descriptor's counter holds, as on Linux
BSD_EAFNOSUPPORT = 97
BSD_EADDRINUSE = 98
BSD_EADDRNOTAVAIL = 99
BSD_ENETUNREACH = 101
POLLIN, POLLOUT, POLLNVAL = 0x1, 0x4, 0x20

AF_INET = 2
SOCK_STREAM, SOCK_DGRAM = 1, 2
LOCALHOST = b"\x7f\0\0\1"
LOOPBACK_ADDRS = (LOCALHOST, b"\0\0\0\0")


def _inet_address(sockaddr: bytes) -> tuple[bytes, int] | None:
    """The address and port of a BSD sockaddr_in (length, family, big-endian port, address), or None."""
    if len(sockaddr) < 8 or sockaddr[1] != AF_INET:
        return None
    return sockaddr[4:8], struct.unpack_from(">H", sockaddr, 2)[0]


def _sockaddr(address: bytes, port: int) -> bytes:
    return struct.pack(">BBH4s8x", 16, AF_INET, port, address)


def _format(address: bytes, port: int) -> str:
    return f"{'.'.join(map(str, address))}:{port}"


@dataclass
class _Socket:
    domain: int
    type: int
    protocol: int
    address: bytes = b"\0\0\0\0"
    port: int = 0  # 0 until the socket is bound
    pending: deque[_Socket] = field(default_factory=deque)  # connections that wait for Accept
    connected: bool = False

    @property
    def kind(self) -> int:
        """The socket type without its flags (such as SOCK_NONBLOCK): each type, TCP's SOCK_STREAM and
        UDP's SOCK_DGRAM, has ports of its own."""
        return self.type & 0xFFFF


@dataclass
class _EventFd:
    counter: int
    flags: int

    SEMAPHORE = 0x1  # a read takes 1 from the counter instead of all of it

    def read(self) -> int:
        value = 1 if self.flags & self.SEMAPHORE else self.counter
        self.counter -= value
        return value


@dataclass
class _BsdState:
    next_fd: int = 3
    next_port: int = 49152
    sockets: dict[int, _Socket] = field(default_factory=dict)
    listeners: dict[tuple[int, int], _Socket] = field(default_factory=dict)  # (kind, port) -> listening socket
    eventfds: dict[int, _EventFd] = field(default_factory=dict)  # the descriptors EventFd made

    def add(self, sock: _Socket) -> int:
        fd = self.next_fd
        self.next_fd += 1
        self.sockets[fd] = sock
        return fd

    def in_use(self, kind: int, port: int, by: _Socket | None = None) -> bool:
        """Whether a socket of the type `kind` other than `by` holds the port: bound to it, listening on
        it or connected through it. siicl has only the loopback, so every address shares the port; TCP
        and UDP ports are apart, as on a console."""
        return any(sock.port == port and sock.kind == kind for sock in self.sockets.values() if sock is not by)

    def alloc_port(self, kind: int) -> int | None:
        """The next ephemeral port no socket of the type `kind` holds, from 49152 to 65535, or None when
        all are held."""
        for _ in range(65536 - 49152):
            port = self.next_port
            self.next_port = port + 1 if port < 65535 else 49152
            if not self.in_use(kind, port):
                return port
        return None


class NetworkRequest(Service):
    name = "nifm IRequest"

    def __init__(self, process) -> None:
        super().__init__(process)
        self.events = (Event("network request 0"), Event("network request 1"))

    GetRequestState = stub(0, "GetRequestState", None, "I", NIFM_REQUEST_STATE_FREE)
    GetResult = stub(1, "GetResult", result=RESULT_NO_NETWORK)

    @command(2)
    def GetSystemEventReadableHandles(self, call: Call) -> int:
        for e in self.events:
            call.copy(e.readable)
        return 0

    Cancel = stub(3, "Cancel")

    @command(4)
    def Submit(self, call: Call) -> int:
        self.events[0].signal(self.process)
        return 0

    SetRequirement = stub(5, "SetRequirement")
    SetRequirementPreset = stub(6, "SetRequirementPreset", "I")
    SetPriority = stub(8, "SetPriority", "I")
    SetNetworkProfileId = stub(9, "SetNetworkProfileId")
    SetRejectable = stub(10, "SetRejectable", "B")
    SetConnectionConfirmationOption = stub(11, "SetConnectionConfirmationOption", "b")
    SetPersistent = stub(12, "SetPersistent", "B")
    SetInstant = stub(13, "SetInstant", "B")
    SetSustainable = stub(14, "SetSustainable", "B")
    SetRawPriority = stub(15, "SetRawPriority", "B")
    SetGreedy = stub(16, "SetGreedy", "B")
    SetSharable = stub(17, "SetSharable", "B")
    SetRequirementByRevision = stub(18, "SetRequirementByRevision", "I")
    GetRevision = stub(20, "GetRevision", None, "I", 0)
    SetKeptInSleep = stub(23, "SetKeptInSleep", "B")
    RegisterSocketDescriptor = stub(24, "RegisterSocketDescriptor", "i")
    UnregisterSocketDescriptor = stub(25, "UnregisterSocketDescriptor", "i")


class GeneralService(Service):
    name = "nifm IGeneralService"

    @command(1)
    def GetClientId(self, call: Call) -> int:
        call.write(call.out_buffer(0), (1).to_bytes(4, "little"))
        return 0

    @command(4)
    def CreateRequest(self, call: Call) -> int:
        call.note(f"requirement preset {call.arg('I')}")
        call.push_object(NetworkRequest(self.process))
        return 0

    GetCurrentNetworkProfile = stub(5, "GetCurrentNetworkProfile", result=RESULT_NO_NETWORK)
    GetCurrentIpAddress = stub(12, "GetCurrentIpAddress", result=RESULT_NO_NETWORK)
    GetInternetConnectionStatus = stub(18, "GetInternetConnectionStatus", result=RESULT_NO_NETWORK)
    # What the Switch 2's SDK sends for GetCurrentNetworkProfile, with a C buffer for the profile.
    GetCurrentNetworkProfile101 = stub(101, "command 101 (GetCurrentNetworkProfile)", result=RESULT_NO_NETWORK)
    IsWirelessCommunicationEnabled = stub(17, "IsWirelessCommunicationEnabled", None, "B", 0)
    IsEthernetCommunicationEnabled = stub(20, "IsEthernetCommunicationEnabled", None, "B", 0)
    IsAnyInternetRequestAccepted = stub(21, "IsAnyInternetRequestAccepted", None, "B", 0)
    IsAnyForegroundRequestAccepted = stub(22, "IsAnyForegroundRequestAccepted", None, "B", 0)


@service("nifm:u", "nifm:a", "nifm:s")
class NetworkInterface(Service):
    name = "nifm"

    @command(4)
    def CreateGeneralServiceOld(self, call: Call) -> int:
        call.push_object(GeneralService(self.process))
        return 0

    @command(5)
    def CreateGeneralService(self, call: Call) -> int:
        call.push_object(GeneralService(self.process))
        return 0


@service("ldr:ro", "ro:1")
class RelocatableObjects(Service):
    """Loading of modules at run time (NRO files). siicl only takes the process handle for now."""

    name = "ldr:ro"

    RegisterProcessHandle = stub(4, "RegisterProcessHandle", "Q")
    RegisterProcessModuleInfo = stub(10, "RegisterProcessModuleInfo")


class Profile(Service):
    name = "acc IProfile"

    @command(0)
    def Get(self, call: Call) -> int:
        call.out += self._base()
        call.write(call.out_buffer(0), bytes(0x80))  # user data
        return 0

    @command(1)
    def GetBase(self, call: Call) -> int:
        call.out += self._base()
        return 0

    GetImageSize = stub(10, "GetImageSize", None, "I", 0)
    LoadImage = stub(11, "LoadImage", None, "I", 0)

    def _base(self) -> bytes:
        """ProfileBase: user ID, last edit time, nickname (0x21 bytes, padded to 0x38 bytes in all)."""
        return USER_ID + (1_767_225_600).to_bytes(8, "little") + USER_NICKNAME.ljust(0x20, b"\0")


class ManagerForApplication(Service):
    name = "acc IManagerForApplication"

    CheckAvailability = stub(0, "CheckAvailability", result=RESULT_NO_NETWORK)
    GetAccountId = stub(1, "GetAccountId", None, "Q", 0x5349_4943_4C00_0001)


@service("acc:u0")
class Account(Service):
    name = "acc:u0"

    GetUserCount = stub(0, "GetUserCount", None, "i", 1)

    @command(1)
    def GetUserExistence(self, call: Call) -> int:
        call.push("B", int(call.payload[:16] == USER_ID))
        return 0

    @command(2)
    def ListAllUsers(self, call: Call) -> int:
        call.write(call.out_buffer(0), USER_ID)
        return 0

    @command(3)
    def ListOpenUsers(self, call: Call) -> int:
        call.write(call.out_buffer(0), USER_ID)
        return 0

    @command(4)
    def GetLastOpenedUser(self, call: Call) -> int:
        call.out += USER_ID
        return 0

    @command(5)
    def GetProfile(self, call: Call) -> int:
        call.push_object(Profile(self.process))
        return 0

    IsUserRegistrationRequestPermitted = stub(50, "IsUserRegistrationRequestPermitted", None, "B", 0)
    InitializeApplicationInfoV0 = stub(100, "InitializeApplicationInfoV0", "Q")

    @command(101)
    def GetBaasAccountManagerForApplication(self, call: Call) -> int:
        call.push_object(ManagerForApplication(self.process))
        return 0

    InitializeApplicationInfo = stub(140, "InitializeApplicationInfo", "Q")

    @command(141)
    def ListQualifiedUsers(self, call: Call) -> int:
        call.write(call.out_buffer(0), USER_ID)
        return 0

    IsUserAccountSwitchLocked = stub(150, "IsUserAccountSwitchLocked", None, "B", 0)
    InitializeApplicationInfoV2 = stub(160, "InitializeApplicationInfoV2", "Q")


@service("bsd:u", "bsd:s")
class Sockets(Service):
    """BSD sockets. siicl has no network: sockets connect only to each other, through the loopback."""

    name = "bsd"

    def _state(self) -> _BsdState:
        return self.process.services.setdefault("bsd", _BsdState())

    def _socket(self, call: Call, fd: int, fmt: str = "ii") -> _Socket | None:
        """The socket with this descriptor, or None after answering EBADF in the command's output format."""
        sock = self._state().sockets.get(fd)
        if sock is None:
            call.note(f"fd {fd}: EBADF")
            call.push(fmt, -1, BSD_EBADF, *[0] * (len(fmt) - 2))
        return sock

    @command(0)
    def RegisterClient(self, call: Call) -> int:
        call.push("i", 0)
        return 0

    @command(1)
    def StartMonitoring(self, call: Call) -> int:
        return 0

    @command(2)
    def Socket(self, call: Call) -> int:
        domain, socket_type, protocol = call.args("iii")
        fd = self._state().add(_Socket(domain, socket_type, protocol))
        call.note(f"domain {domain}, type {socket_type}, protocol {protocol}: fd {fd}")
        call.push("ii", fd, 0)
        return 0

    # An array of pollfd {i32 fd, i16 events, i16 revents} in an X buffer, written back with the revents to
    # the C buffer. No data moves between siicl's sockets, so a socket is readable only while it listens
    # with connections to accept, and writable once it is connected. Poll never waits: with nothing ready
    # it answers 0 at once, as when the timeout runs out, so the caller polls again.
    @command(6)
    def Poll(self, call: Call) -> int:
        nfds, timeout = call.args("Ii")
        data = bytearray(call.in_buffer(0)[: nfds * 8])
        sockets = self._state().sockets
        ready, notes = 0, []
        eventfds = self._state().eventfds
        for offset in range(0, len(data) - 7, 8):
            fd, events = struct.unpack_from("<ih", data, offset)
            sock = sockets.get(fd)
            if fd in eventfds:  # readable while its counter is above 0, always writable
                revents = ((POLLIN if eventfds[fd].counter else 0) | POLLOUT) & events
            elif sock is None:
                revents = POLLNVAL if fd >= 0 else 0
            else:
                revents = (POLLIN if sock.pending else 0) | (POLLOUT if sock.connected else 0)
                revents &= events
            struct.pack_into("<h", data, offset + 6, revents)
            ready += revents != 0
            notes.append(f"fd {fd} {events:#x}->{revents:#x}")
        call.write(call.out_buffer(0), bytes(data))
        call.note(f"{', '.join(notes)}, timeout {timeout}: {ready}")
        call.push("ii", ready, 0)
        return 0

    @command(12)
    def Accept(self, call: Call) -> int:
        fd = call.arg("i")
        if (listener := self._socket(call, fd, "iiI")) is None:
            return 0
        if not listener.pending:
            call.note(f"fd {fd}: EAGAIN")
            call.push("iiI", -1, BSD_EAGAIN, 0)
            return 0
        client = listener.pending.popleft()
        sock = _Socket(listener.domain, listener.type, listener.protocol, listener.address, listener.port)
        sock.connected = True
        new_fd = self._state().add(sock)
        address = _sockaddr(client.address, client.port)
        call.write(call.out_buffer(0), address)
        call.note(f"fd {fd}: fd {new_fd}")
        call.push("iiI", new_fd, 0, len(address))
        return 0

    # A sockaddr_in (16 bytes) of the loopback, the one interface siicl has: 127.0.0.1, or the
    # any-address 0.0.0.0, which is the loopback here. Port 0 takes an ephemeral port. A socket is bound
    # once, by Bind, or by Connect or Listen when it is not.
    @command(13)
    def Bind(self, call: Call) -> int:
        fd = call.arg("i")
        if (sock := self._socket(call, fd)) is None:
            return 0
        sockaddr = call.in_buffer(0)
        inet = _inet_address(sockaddr)
        text = f"fd {fd}, {_format(*inet) if inet else sockaddr.hex()}"
        if len(sockaddr) < 2 or (sockaddr[1] == AF_INET and len(sockaddr) < 16):
            return self._fail(call, text, "EINVAL", BSD_EINVAL)
        if sockaddr[1] != AF_INET:
            return self._fail(call, text, "EAFNOSUPPORT", BSD_EAFNOSUPPORT)
        if inet[0] not in LOOPBACK_ADDRS:
            return self._fail(call, text, "EADDRNOTAVAIL", BSD_EADDRNOTAVAIL)
        if sock.port:
            return self._fail(call, text, f"EINVAL, bound to port {sock.port} already", BSD_EINVAL)
        state = self._state()
        port = inet[1] or state.alloc_port(sock.kind)
        if port is None or state.in_use(sock.kind, port, sock):
            return self._fail(call, f"fd {fd}, {_format(inet[0], port or 0)}", "EADDRINUSE", BSD_EADDRINUSE)
        sock.address, sock.port = inet[0], port
        call.note(f"fd {fd}, {_format(sock.address, sock.port)}")
        call.push("ii", 0, 0)
        return 0

    @staticmethod
    def _fail(call: Call, text: str, name: str, number: int) -> int:
        """Answer a call that failed: -1 and the errno `number`, noted as `name` after `text`."""
        call.note(f"{text}: {name}")
        call.push("ii", -1, number)
        return 0

    # siicl has no network: a socket connects only to a socket listening on the loopback.
    @command(14)
    def Connect(self, call: Call) -> int:
        fd = call.arg("i")
        if (sock := self._socket(call, fd)) is None:
            return 0
        state = self._state()
        sockaddr = call.in_buffer(0)
        inet = _inet_address(sockaddr)
        listener = state.listeners.get((sock.kind, inet[1])) if inet and inet[0] in LOOPBACK_ADDRS else None
        if listener is None:
            call.note(f"fd {fd}, {_format(*inet) if inet else sockaddr.hex()}: ENETUNREACH")
            call.push("ii", -1, BSD_ENETUNREACH)
            return 0
        if not sock.port:
            if (port := state.alloc_port(sock.kind)) is None:
                call.note(f"fd {fd}: EADDRNOTAVAIL")
                call.push("ii", -1, BSD_EADDRNOTAVAIL)
                return 0
            sock.address, sock.port = LOCALHOST, port
        listener.pending.append(sock)
        sock.connected = True
        call.note(f"fd {fd}, loopback port {listener.port}")
        call.push("ii", 0, 0)
        return 0

    @command(16)
    def GetSockName(self, call: Call) -> int:
        fd = call.arg("i")
        if (sock := self._socket(call, fd, "iiI")) is None:
            return 0
        address = _sockaddr(sock.address, sock.port)
        call.write(call.out_buffer(0), address)
        call.note(f"fd {fd}, port {sock.port}")
        call.push("iiI", 0, 0, len(address))
        return 0

    @command(18)
    def Listen(self, call: Call) -> int:
        fd, backlog = call.args("ii")
        if (sock := self._socket(call, fd)) is None:
            return 0
        state = self._state()
        if not sock.port:  # an unbound socket listens on an ephemeral port, as on Linux
            sock.port = state.alloc_port(sock.kind) or 0
        if not sock.port or state.listeners.get((sock.kind, sock.port), sock) is not sock:
            call.note(f"fd {fd}, backlog {backlog}, port {sock.port}: EADDRINUSE")
            call.push("ii", -1, BSD_EADDRINUSE)
            return 0
        state.listeners[sock.kind, sock.port] = sock
        call.note(f"fd {fd}, backlog {backlog}, port {sock.port}")
        call.push("ii", 0, 0)
        return 0

    # EventFd: the flags (bit 0: semaphore, bit 2: non-blocking), then the counter's first value, a u64.
    # The answer is the descriptor and errno. Read and Write move the counter, 8 bytes at a time.
    @command(31)
    def EventFd(self, call: Call) -> int:
        flags, value = call.args("I4xQ")
        state = self._state()
        fd = state.next_fd
        state.next_fd += 1
        state.eventfds[fd] = _EventFd(value, flags)
        call.note(f"{value}, flags {flags:#x}: fd {fd}")
        call.push("ii", fd, 0)
        return 0

    # The descriptor, and the bytes in an A buffer. An event descriptor adds the u64 it is given to its
    # counter; no data moves between siicl's sockets, so a socket takes none.
    @command(24)
    def Write(self, call: Call) -> int:
        fd = call.arg("i")
        data = call.in_buffer(0)
        if (event := self._state().eventfds.get(fd)) is not None and len(data) >= 8:
            value = struct.unpack_from("<Q", data)[0]
            if value == EVENTFD_MAX + 1:
                return self._fail(call, f"fd {fd}, {value:#x}", "EINVAL", BSD_EINVAL)
            if event.counter + value > EVENTFD_MAX:  # Linux blocks until a read makes room; siicl can't wait here
                return self._fail(call, f"fd {fd}, {value:#x}", "EAGAIN", BSD_EAGAIN)
            event.counter += value
            call.note(f"fd {fd}: counter {event.counter}")
            call.push("ii", 8, 0)
            return 0
        if event is not None:
            return self._fail(call, f"fd {fd}, {len(data)} bytes", "EINVAL", BSD_EINVAL)
        if self._socket(call, fd) is None:
            return 0
        return self._fail(call, f"fd {fd}", "EAGAIN", BSD_EAGAIN)

    # The descriptor; the bytes go to a B buffer. An event descriptor gives its counter (1 of it as a
    # semaphore), or EAGAIN while it is 0: siicl doesn't block the caller. A socket has no data.
    @command(25)
    def Read(self, call: Call) -> int:
        fd = call.arg("i")
        out = call.out_buffer(0)
        if (event := self._state().eventfds.get(fd)) is not None and event.counter and out.size >= 8:
            value = event.read()
            call.write(out, struct.pack("<Q", value))
            call.note(f"fd {fd}: {value}")
            call.push("ii", 8, 0)
            return 0
        if event is None and self._socket(call, fd) is None:
            return 0
        return self._fail(call, f"fd {fd}", "EAGAIN", BSD_EAGAIN)

    @command(26)
    def Close(self, call: Call) -> int:
        fd = call.arg("i")
        if self._state().eventfds.pop(fd, None) is not None:
            call.note(f"fd {fd}")
            call.push("ii", 0, 0)
            return 0
        if (sock := self._socket(call, fd)) is None:
            return 0
        state = self._state()
        del state.sockets[fd]
        if state.listeners.get((sock.kind, sock.port)) is sock:
            del state.listeners[sock.kind, sock.port]
        call.note(f"fd {fd}")
        call.push("ii", 0, 0)
        return 0

    # A Switch 2 command the sample sends instead of RegisterClient: a 16-byte configuration and the
    # process ID, without the transfer memory RegisterClient takes.
    @command(36)
    def RegisterClient36(self, call: Call) -> int:
        call.note(call.payload[:16].hex())
        call.push("i", 0)
        return 0


@service("nsd:a", "nsd:u")
class NetworkServiceDiscovery(Service):
    """Which of Nintendo's server environments the console uses."""

    name = "nsd"
    ENVIRONMENT = b"lp1"  # retail consoles' environment

    # A u32, then the identifier, 8 bytes, in a B buffer.
    @command(11)
    def GetEnvironmentIdentifier(self, call: Call) -> int:
        out = call.out_buffer(0)
        call.write(out, self.ENVIRONMENT.ljust(out.size, b"\0")[: out.size])
        call.note(self.ENVIRONMENT.decode())
        return 0


class NfpUser(Service):
    """The NFC (amiibo) interface of an application. siicl has no NFC reader: the interface initializes and
    finds no device."""

    name = "nfp IUser"
    STATE_NONE, STATE_INITIALIZED = 0, 1

    def __init__(self, process) -> None:
        super().__init__(process)
        self.state = self.STATE_NONE

    # The applet resource user ID, a reserved u64, the process ID, and the SDK's version in an X buffer.
    @command(0)
    def Initialize(self, call: Call) -> int:
        call.note(f"{call.arg('Q'):#x}")
        self.state = self.STATE_INITIALIZED
        return 0

    @command(1)
    def Finalize(self, call: Call) -> int:
        self.state = self.STATE_NONE
        return 0

    @command(19)
    def GetState(self, call: Call) -> int:
        call.push("I", self.state)
        return 0

    # The event the interface signals when NFC becomes available or unavailable; it never changes here.
    @command(23)
    def AttachAvailabilityChangeEvent(self, call: Call) -> int:
        call.copy(self.process.services.setdefault("nfp availability", Event("nfp availability")).readable)
        return 0


@service("nfp:user")
class NfcUser(Service):
    name = "nfp:user"

    @command(0)
    def CreateUserInterface(self, call: Call) -> int:
        call.push_object(NfpUser(self.process))
        return 0


@service("ssl", "ssl:s")
class Ssl(Service):
    """TLS. The game only says which version of the interface it speaks: without a network it makes no connection."""

    name = "ssl"

    @command(5)
    def SetInterfaceVersion(self, call: Call) -> int:
        (version,) = call.args("I")
        self.process.services["ssl interface version"] = version
        call.note(f"version {version}")
        return 0
