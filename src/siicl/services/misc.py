"""Small services a game opens at startup: parental controls, add-on content, error contexts and random numbers."""

from __future__ import annotations

import hashlib

from siicl.kernel import Event
from siicl.services.base import Call, Service, command, service, stub


class ParentalControlService(Service):
    name = "pctl IParentalControlService"

    Initialize = stub(1, "Initialize")
    CheckFreeCommunicationPermission = stub(1001, "CheckFreeCommunicationPermission")
    ConfirmStereoVisionPermission = stub(1013, "ConfirmStereoVisionPermission")
    IsFreeCommunicationAvailable = stub(1018, "IsFreeCommunicationAvailable")
    IsRestrictionEnabled = stub(1031, "IsRestrictionEnabled", "", "B", 0)
    GetSafetyLevel = stub(1032, "GetSafetyLevel", "", "I", 0)
    IsStereoVisionPermitted = stub(1065, "IsStereoVisionPermitted", "", "B", 1)
    IsPairingActive = stub(1403, "IsPairingActive", "", "B", 0)
    IsRestrictedByPlayTimer = stub(1473, "IsRestrictedByPlayTimer", "", "B", 0)

    @command(1457)
    def GetPlayTimerEventToRequestSuspension(self, call: Call) -> int:
        call.copy(self.process.services.setdefault("pctl suspension", Event("play timer suspension")).readable)
        return 0


@service("pctl", "pctl:a", "pctl:s", "pctl:r")
class ParentalControl(Service):
    name = "pctl"

    @command(0)
    def CreateService(self, call: Call) -> int:
        call.push_object(ParentalControlService(self.process))
        return 0

    @command(1)
    def CreateServiceWithoutInitialize(self, call: Call) -> int:
        call.push_object(ParentalControlService(self.process))
        return 0


@service("aoc:u")
class AddOnContent(Service):
    """The game's add-on content: siicl reports none."""

    name = "aoc:u"

    CountAddOnContent = stub(2, "CountAddOnContent", None, "I", 0)
    ListAddOnContent = stub(3, "ListAddOnContent", None, "I", 0)
    GetAddOnContentBaseId = stub(5, "GetAddOnContentBaseId", None, "Q", 0x0400_0000_0000_1000)
    PrepareAddOnContent = stub(7, "PrepareAddOnContent")
    # Whether the content the game mounted is still there, for its process ID: siicl has none to lose.
    CheckAddOnContentMountStatus = stub(50, "CheckAddOnContentMountStatus")

    @command(8)
    def GetAddOnContentListChangedEvent(self, call: Call) -> int:
        call.copy(self.process.services.setdefault("aoc changed", Event("add-on content list changed")).readable)
        return 0

    @command(10)
    def GetAddOnContentListChangedEventWithProcessId(self, call: Call) -> int:
        return self.GetAddOnContentListChangedEvent(call)

    @command(100)
    def CreateEcPurchasedEventManager(self, call: Call) -> int:
        call.push_object(PurchaseEventManager(self.process))
        return 0

    @command(101)
    def CreatePermanentEcPurchasedEventManager(self, call: Call) -> int:
        call.push_object(PurchaseEventManager(self.process))
        return 0


class PurchaseEventManager(Service):
    name = "aoc IPurchaseEventManager"

    SetDefaultDeliveryTarget = stub(0, "SetDefaultDeliveryTarget")
    SetDeliveryTarget = stub(1, "SetDeliveryTarget")

    @command(2)
    def GetPurchasedEventReadableHandle(self, call: Call) -> int:
        call.copy(self.process.services.setdefault("aoc purchased", Event("add-on content purchased")).readable)
        return 0


class ContextRegistrar(Service):
    name = "ectx IContextRegistrar"

    Complete = stub(0, "Complete")


@service("ectx:aw", "ectx:w")
class ErrorContext(Service):
    name = "ectx"

    @command(0)
    def CreateContextRegistrar(self, call: Call) -> int:
        call.push_object(ContextRegistrar(self.process))
        return 0


@service("csrng")
class RandomNumbers(Service):
    """Random bytes. siicl makes them from a fixed seed, so that every run is the same."""

    name = "csrng"

    @command(0)
    def GetRandomBytes(self, call: Call) -> int:
        buffer = call.out_buffer(0)
        counter = self.process.services.get("csrng counter", 0)
        data = bytearray()
        while len(data) < buffer.size:
            data += hashlib.sha256(b"siicl csrng %d" % counter).digest()
            counter += 1
        self.process.services["csrng counter"] = counter
        call.write(buffer, bytes(data[: buffer.size]))
        call.note(f"{buffer.size:#x} bytes")
        return 0


class ChatUserService(Service):
    name = "chat IUserService"

    @command(1)
    def GetEvent(self, call: Call) -> int:
        call.copy(self.process.services.setdefault("chat event", Event("chat")).readable)
        return 0


class ChatCameraService(Service):
    """The object chat:u command 3 makes for the SDK's virtual camera, which shares a player's camera in a chat.
    It answers no command yet: the boot calls none."""

    name = "chat camera service"


@service("chat:u")
class Chat(Service):
    """Voice and video chat between players, new on the Switch 2. No public documentation names the commands.

    The SDK's chat library makes a user service object with command 0 and takes an event from the object's
    command 1. siicl never signals the event: nobody chats. Command 3 makes the virtual camera's object the same way,
    from a u64 and the process ID. Command 11 fills a 0xf0-byte chat state (see GetChatState).
    """

    name = "chat:u"

    @command(0)
    def CreateUserService(self, call: Call) -> int:
        call.push_object(ChatUserService(self.process))
        return 0

    @command(3)
    def CreateCameraService(self, call: Call) -> int:
        (value,) = call.args("Q")
        call.note(f"{value:#x}, process ID")
        call.push_object(ChatCameraService(self.process))
        return 0

    @command(11)
    def GetChatState(self, call: Call) -> int:
        """The SDK's nn::chat::GetChattingUid sends no arguments and one C buffer of 0xf0 bytes, and takes the
        user ID of the player who is chatting from bytes 24 to 40 when the result is 0. The rest of the state is
        unknown. An offline console has no chat, so siicl answers zeros: the invalid user ID, nobody chatting."""
        buffer = call.out_buffer(0)
        call.write(buffer, bytes(buffer.size))
        call.note(f"{buffer.size:#x} bytes, nobody chatting")
        return 0


@service("prepo:u", "prepo:a", "prepo:a2", "prepo:m", "prepo:s")
class PlayReport(Service):
    """The play report service: a game saves reports of what its player does, and the console uploads them
    later. siicl discards the reports and answers each command with success, as a console does offline.

    The SDK's nn::prepo::PlayReport::Save(uid) sends command 10107 with a user ID, the process ID, a pointer
    buffer (X) and a map-alias buffer (A) holding the report. The command numbers differ from the Switch 1's.
    """

    name = "prepo"

    SaveReportWithUser = stub(10107, "SaveReportWithUser")
