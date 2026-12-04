# Booting a game

`siicl boot <file.nup>` loads a game's executables, starts its main thread and runs the game's threads until the game needs something siicl does not implement yet. It writes what happened to `boot.log` in `~/.cache/siicl/<title id>/` (`%LOCALAPPDATA%\siicl\<title id>\` on Windows). It refuses to start when `boot.log` or the `frames` folder there is a symbolic link (or a junction on Windows), since it would write or delete files through it, wherever it leads.

Options:

- `--seconds`: how much guest time the run may use (60 seconds by default)
- `--cpu`: the CPU emulator that runs the game's code, `dynarmic` or `unicorn`. Without the option, siicl uses dynarmic if its library in `native/` is built, and says so and uses Unicorn if it is not ([cpu-backend.md](cpu-backend.md)). The boot log names the backend.
- `--stub-unknown`: answer each service command siicl does not implement with success and no data, and hand out an empty service for each service it does not know, instead of ending the run. The log lists every command answered this way. This shows how far a game gets and what it asks for next, but the game may then fail in other ways, so use it to explore, not as a result.
- `--save DIR`: keep the game's save data in the folder `DIR` between boots, as a console keeps it. Each save the game opens starts as a copy of its folder in `DIR` (or empty, when `DIR` has none), and each commit the game sends replaces that folder with the save as the game has it then, so that what the game commits stays for the next boot and what it writes without committing does not. A commit writes the new copy beside the folder before it takes the folder's place, and a boot that finds a commit stopped on the way goes back to the last commit that finished. A commit the host fails, on a full disk say, leaves the folder as the last commit that finished, and the game gets the result a console gives for it. Boots that share `DIR` take turns with a save: a boot locks the file `NAME.lock` beside the save's folder (with `flock`, or `msvcrt.locking` on Windows) while it copies the folder or replaces it, so that it never takes another boot's commit in progress for a stopped one. The last commit to finish is the one that stays. A save's folder is named `SPACE-TYPE-PROGRAM-USER-SYSTEMID-RANK-INDEX`: the save data space and type as numbers (1 and 1 for a user's account save), the program ID (the game's title ID when the game asks for its own save with 0), the user ID, the system save data ID (each in hex, 16, 32 and 16 digits), the rank and the index. The boot log names the folder of each save the game opens, so a boot without the option shows what to put in `DIR`. When siicl does not know the game's program ID (an extracted ExeFS without `main.npdm`, say), a save the game asks for with 0 is not kept in `DIR`, since every such game would share its folder: the boot log says so, and the save lasts for that boot only. `DIR` must be outside the repository, since save data comes from the game, and must not hold the boot's output folder, where the boot keeps the copy of the save data the game works on: siicl refuses the output folder itself and a folder that holds it. Without the option each boot starts with empty save data.
- `--input SPEC`: press player 1's buttons and tilt its sticks at given times of guest time, such as `--input "A@8+0.2,START@12"` (see [Scripted input](#scripted-input))

## Running on Windows

siicl runs on Windows as a native program, as on Linux: the same Python code, with the dynarmic and lz4 libraries built as DLLs ([cpu-backend.md](cpu-backend.md#for-windows)), Vulkan through the driver's `vulkan-1.dll`, and a Win32 window. On a host that runs Linux in WSL beside Windows, `scripts/windows.sh` runs it on Windows from WSL. The repository stays on WSL's disk, and the script copies it and the DLLs to `%USERPROFILE%\siicl` before each run. It needs uv for Windows (`winget.exe install astral-sh.uv`), which fetches Python and Unicorn:

```sh
scripts/windows.sh run boot 'D:\games\game.nup' --gpu vulkan --window
scripts/windows.sh test -q
```

Keep the dump and the `--save` folder on a Windows drive, where Windows reads them at full speed. A WSL path is passed to Windows as a `\\wsl.localhost` path, which Windows reads several times slower. In WSL, Vulkan has only lavapipe, which renders on the CPU, so draws are much faster on Windows' own driver. The boot log's `vulkan device` line names the GPU that drew the frames.

## The CPU

The game's code runs in one of two CPU emulators, which the kernel uses through the same interface:

- **dynarmic** (`siicl.dynarmic`), a JIT compiler, in siicl's fork that adds the instructions game code needs. It is the default, and runs the sample's boot about nine times faster than Unicorn. It stops at a few instructions that it still lacks; [cpu-backend.md](cpu-backend.md) lists them.
- **Unicorn** (`siicl.cpu`), the CPU emulator built on QEMU, with its `max` CPU model. That model implements every architecture feature the scanner finds in game code: LSE atomics, LDAPR, dot product, half precision, CRC32, AES and SHA. siicl uses it when the dynarmic library isn't built, and the tests use it as the reference for dynarmic.

Both run pointer authentication as with the keys off. PAC instructions then leave pointers unchanged, AUT instructions always succeed and RETAB returns like RET. That is the treatment the scan report asks for. Unicorn runs the code at EL1 for this.

One known error of Unicorn: version 2.1.4 computes `LDSMAX` and `LDSMIN` wrongly at 8, 16 and 32 bits when their operand is negative at that size, because it compares the operand as an unsigned number. The sample's code contains the 32-bit forms. [cpu-backend.md](cpu-backend.md) has the measurement.

`Cpu.run()` runs until one of these stops it:

| Stop | Meaning |
|---|---|
| `svc` | An SVC instruction. The PC already points past it. |
| `fault` | A read, write or instruction fetch at an address that is unmapped or does not allow that access. |
| `undefined` | An instruction the CPU does not implement. |
| `break` | A BRK instruction. |
| `limit` | The instruction budget given to `run()` ran out. |

## The address space

Games use the 64-bit process type with a 39-bit address space, and siicl supports only that type. The system places each region at a random address. siicl uses fixed addresses, so every run places everything at the same address and two boot logs can be compared line by line. The game asks the kernel where the regions are (with GetInfo), so it does not depend on the addresses.

| Region | Start | Size | Holds |
|---|---|---|---|
| Address space | 0x8000000 | 512 GiB minus 128 MiB | Everything the process can map |
| Code | 0x8000000 | 16 GiB minus 128 MiB | The modules |
| Alias | 64 GiB | 64 GiB | Memory mapped with MapPhysicalMemory |
| Heap | 128 GiB | 32 GiB | The heap that SetHeapSize grows |
| Stack | 192 GiB | 2 GiB | Thread stacks, and memory mapped there with MapMemory |
| Kernel map | 256 GiB | 64 GiB | Pages the kernel maps for the process, such as thread-local storage |
| Remote | 384 GiB | 32 GiB | The Switch 2's remote region, which GetInfo reports; nothing is mapped there yet |

QueryMemory reports addresses past the end of the address space as one inaccessible range.

Each mapped range has a memory state, as QueryMemory reports it: `code` for .text and .rodata, `code_data` for .data and .bss, `normal` for the heap and physical memory, `stack` and `thread_local`.

Every mapping is backed by host memory that siicl allocates. Unicorn maps the guest pages straight onto it, so two guest ranges can share the same memory. MapMemory uses this to show heap pages in the stack region.

## Loading the modules

The modules are the NSO files in the exefs (`siicl.loader`). They go one after another from the start of the code region, each starting on a page boundary, in the system loader's order: rtld, main, subsdk0 to subsdk9, then sdk. In each module:

- .text is mapped read and execute
- .rodata is mapped read-only
- .data, with .bss after it, is mapped read and write; .bss starts as zeros

The loader does not relocate anything. rtld, the first module, runs first and relocates itself and the other modules.

For Unicorn, the loader changes one kind of instruction. Each read of the system counter (`MRS Xt, CNTPCT_EL0` or `CNTVCT_EL0`) becomes `SVC #(0xF000 + t)`, which siicl answers with its virtual time (see below). Real SVC numbers are below 0x100, so these never collide with them. dynarmic answers counter reads itself with the same virtual time, so for it the loader changes nothing.

## The main thread

`siicl.kernel.Process` sets up the main thread as the system does:

- Its stack is mapped in the stack region, with the size the NPDM gives. SP starts at the top.
- Its thread-local storage is a 0x200-byte slot in a page mapped in the kernel map region. TPIDRRO_EL0 holds its address. A page holds eight slots, and each new thread takes the next free one.
- PC is the first instruction of the first module, X0 is 0 and X1 is the main thread's handle.
- Its priority and core come from the NPDM.

Handles have the kernel's format: the slot index in the low 15 bits and a serial number above them, so the first handle is 0x8000.

## Threads and time

Threads take turns on the one CPU. The scheduler keeps a run queue for each core the NPDM allows, and gives the cores turns in a fixed order. On its turn, a core runs its highest-priority runnable thread until the thread makes an SVC or has run 200,000 instructions (on dynarmic, until the end of the block of translated code in which it reaches 200,000). Threads of equal priority on one core also take turns. Nothing depends on the host's timing, so two runs of the same game do the same thing and write the same log.

Time is virtual. The system counter runs at 19.2 MHz, as on the console. It advances:

- by 0.4 nanoseconds for each instruction of a full 200,000-instruction turn, so 80 microseconds a turn. The figure estimates the console's speed (cores of about 1 GHz that finish two to three instructions per cycle) and is not measured. Work that the console spreads over several cores still takes its turns on the one CPU, so a game's CPU-bound loading takes more guest time than it takes on the console
- by one microsecond for each SVC
- by one tick for each read of the counter, so two reads never return the same value (on Unicorn a read is also an SVC, so it costs the microsecond too)
- to the next timeout or timer, when every thread is waiting. Timers stand for the console's periodic sources, such as the audio renderer's frames and the display's vsync. When every thread waits with no timeout, time goes on until each timer has run once; if none wakes a thread, the boot ends in a deadlock

After each turn, the timers and the timeouts that fell due during it run in the order they fell due, so a timer that signals before a wait's deadline ends the wait, and one after it comes too late.

A thread that is switched out between an exclusive load and its exclusive store keeps its exclusive monitor, which the console's kernel would clear. Games rarely use exclusive loads and stores (the LSE atomics replace them), so siicl does not handle this yet.

## SVCs

`siicl.svcs` implements these SVCs, following switchbrew and the open-source Mesosphere kernel:

- Memory: SetHeapSize, SetMemoryPermission, SetMemoryAttribute, MapMemory, UnmapMemory, QueryMemory, MapPhysicalMemory, UnmapPhysicalMemory
- Threads: CreateThread, StartThread, ExitThread, SleepThread, GetThreadPriority, SetThreadPriority, GetThreadCoreMask, SetThreadCoreMask, GetCurrentProcessorNumber, GetThreadId, GetProcessId, CloseHandle
- Synchronization: WaitSynchronization (on threads so far), CancelSynchronization, ArbitrateLock, ArbitrateUnlock, WaitProcessWideKeyAtomic, SignalProcessWideKey, WaitForAddress, SignalToAddress, SynchronizePreemptionState
- IPC: ConnectToNamedPort (for "sm:"), SendSyncRequest, SendSyncRequestWithUserBuffer
- Events, shared and transfer memory: SignalEvent, ClearEvent, ResetSignal, MapSharedMemory, UnmapSharedMemory, CreateTransferMemory (the lent pages keep only the permission the game asks for, and are locked until the handle is closed)
- Other: GetSystemTick, GetInfo (including the Switch 2's remote region and page size types), Break, OutputDebugString, ExitProcess

MapMemory and SetMemoryPermission accept heap memory and the modules' .data and .bss. The SDK maps thread stacks from its .bss with MapMemory, and makes part of each module's .data read-only after relocating it.

GetInfo reports 9 GiB as the process's total memory. siicl chose this value. An SVC the NPDM does not allow ends the run as a crash, as on the console. Any other SVC, and any GetInfo type siicl does not know, ends the run as unimplemented.

## IPC and services

siicl answers the game's service requests itself, in Python (`siicl.services`). `siicl.ipc` reads and writes the messages: the HIPC layout, with CMIF inside for most services and TIPC for the service manager. The game connects to the "sm:" port, asks the service manager for services by name, and sends requests on the sessions it gets back. A session can become a domain, which holds several objects by ID. The control commands (converting to a domain, cloning a session, the pointer buffer size) are handled too. When the game closes a session, by a close message or by closing its last handle, or closes a domain object, each object it led to lets go of what it holds (a timer, lent transfer memory, a watch on sync points), unless another open session, such as a clone, still leads to it.

The service manager does not check the NPDM's list of services. The sample uses services the list does not name, such as "bsd:s", and stops if the service manager refuses them. The list also does not name the graphics services the SDK uses.

Services so far, each with the commands the sample has used:

| Service | What siicl does |
|---|---|
| `sm:` | Hands out sessions for the services below |
| `lm` | Decodes the game's log packets into log lines, so the game's own messages appear in the boot log |
| `appletOE` | The application proxy and its interfaces: state, self, window, audio, display, library applets and application functions, plus the Switch 2 interfaces. The message queue starts with a focus-change message. The launch parameter for the preselected user gives siicl's one user account. |
| `pctl` and its variants | Parental controls: no restrictions |
| `aoc:u` | Add-on content: none |
| `ectx:aw` | Error contexts: accepted and dropped |
| `time:u`, `time:a`, `time:s` | Clocks that start at 2026-01-01 00:00:00 UTC, a UTC time zone, and the time shared memory |
| `fsp-srv` | The game's romfs, as a RomFS image built from the NUP container. Save data, as a folder `save-XXXXXXXX` (a random name) next to the boot log that the boot makes for itself and removes when it ends, so every boot starts as a console that has never run the game and boots that share an output folder never remove each other's save data: OpenSaveDataFileSystem creates a folder for each save and answers a file system whose files, folders and listings are the folder's. A file is read, written and resized only as its open mode allows, with the results a console gives otherwise. The root folder can be emptied (CleanDirectoryRecursively) but not deleted, as on a console. A host disk that is full or over its quota is answered as a console's lack of space, and a permission the host refuses (or a read-only file system) as permission denied. With `--save DIR` the folder starts as a copy of the save's folder in `DIR`, and Commit copies it back there; without it Commit does nothing, since the game's writes go straight to the folder |
| `nifm:u` | Network requests, which fail: siicl has no network |
| `bsd:u`, `bsd:s` | Socket clients register. Sockets connect only to each other, through loopback: Socket, Bind, Listen, Connect, Accept, GetSockName, Poll and Close. Poll never waits: a socket is readable while it listens with connections to accept, and writable once connected. Bind takes an IPv4 address of the loopback, 127.0.0.1 or the any-address 0.0.0.0 (which means the loopback here), once for each socket: another address is EADDRNOTAVAIL, one that is not IPv4 EAFNOSUPPORT, one shorter than a `sockaddr_in` EINVAL, and a socket bound already (by Bind, Connect or Listen) EINVAL. A port held by a socket of the same type (TCP or UDP) is refused, and an ephemeral port skips such ports |
| `acc:u0` | One user account |
| `csrng` | Random bytes, made from a fixed seed so that every run is the same |
| `ssl`, `ssl:s` | TLS: the game sets the interface version and makes no connection |
| `chat:u` | Chat between players: a user service object whose event is never signalled (command 0), and an object for the virtual camera, which shares a player's camera in a chat (command 3: a u64 and the process ID in; the object answers nothing yet), and a 0xf0-byte chat state in a C buffer (command 11: no arguments; the SDK's `GetChattingUid` reads the chatting player's user ID at offset 24; siicl writes zeros, nobody chatting) |
| `prepo:u` | Play reports. The game saves one report for its player with command 10107 (SaveReportWithUser: a user ID, the process ID, a pointer buffer and a map-alias buffer holding the report); siicl discards it and answers success. The other `prepo` services (`:a`, `:a2`, `:m`, `:s`) lead to the same object. |
| `aud:u` | The Switch 2's user audio session, which hands out the audio managers. Command 2 (a u64 in) returns the audio renderer manager, whose command 4 (GetAudioDeviceServiceWithRevisionInfo) returns the audio device: two active channels (command 5), the speaker output name (commands 3, 10 and 13) and events that are never signalled (commands 4, 11 and 12), and the auto-tune flag of the output volume (command 19 stores a bool, command 20 returns it) |
| `auddmg:u` | The Switch 2's audio device manager, which the SDK opens to choose the default output device. Command 0 (a u32, 2 in the sample, the applet resource user and a zero u64 in, with the process ID) returns the manager session. Its command 0 (ListVirtualDeviceNames: a flag byte and a functionality in) writes the names of the virtual devices with that functionality into a receive buffer, 0x100 bytes each, and returns their count: siicl lists one output device (functionality 1), the speakers, and no others. Command 300 (IsVirtualDeviceStreamFormatSupported: sample format, channels, sample rate and functionality in, the device name in a send buffer) returns 0: siicl accepts every format. Command 401 (GetVirtualDeviceProfile: a functionality in, the device name in a send buffer) fills a receive buffer of 0x228 bytes with the device's profile. The SDK reads two fields of it: a u64 at 0x218, the least latency in nanoseconds, from which it computes the least frame count a stream may request, and a u32 at 0x220, the endpoint that the stream is then created on, which must not be 0. siicl answers a latency of 0 and endpoint 1. Command 700 (AttachStream: a stream number from audsmx:u and a functionality in, the device name in a send buffer) attaches the stream to the device and returns 0. Command 800 (DetachStream: the stream number and a u32) undoes it and returns 0 |
| `audsmx:u` | The Switch 2's audio system mixer, through which the SDK's output stream plays. Command 0 (a u32 and a u64 in, with the process ID and the process handle) returns a user session. Its command 1 (CreateStream: the endpoint, flags, the applet resource user and two u64 in, a name in a send buffer) returns a stream number (a u32) and a stream object. The stream's command 0 (OpenStream: sample format, channels, sample rate, frames per buffer, buffer count and flags in) returns 0, command 4 (SetStreamGain: a float gain and a ramp in nanoseconds) stores the gain, and command 7 (AcquireStreamDataEvent: a mode and a frame count in) returns the stream's data event. The game waits on that event for room to write samples. siicl plays no sound in milestone 1, so it signals the event when the game acquires it and never clears it: the game may always write, and the samples are discarded. Command 8 (ReleaseStreamDataEvent, no data) returns 0. Command 11 (PurgeStream: a frame count in) drops queued samples and returns how many it dropped: 0, since siicl holds none. Command 1 (CloseStream, no data) marks the stream closed and returns 0 |
| `hwopus` | The hardware audio codec. Command 100 opens a client session. The client answers a work buffer size of 0x1000 bytes for command 1 (a u32 in) and for each decoder parameter of command 0 (a send static of 0x120 bytes: kind, sample rate, channels, frame length). Command 10 (Initialize: the work buffer layout, the work buffer as transfer memory and the process handle in) returns 0, a manager object and an event that is never signalled. The manager accepts each decoder instance (command 0: an instance number and a decoder parameter) and decodes nothing yet Command 4 (`nn::codec::InitializeHardwareOpusDecoder`) opens a decoder: the parameter of command 8 (the sample rate, the channel count and two u32s), the work buffer's size, and the work buffer as a copied transfer memory. The decoder's command 8 decodes one packet, in the hardware decoder's framing (its size and final range as big-endian u32s, then the packet), into interleaved 16-bit samples in a B buffer, with a byte in the request that resets the decoder first; it returns the bytes consumed, the samples per channel and a u64 time. siicl decodes no Opus yet: it writes silence as long as the packet, which its TOC byte gives (RFC 6716, section 3.1). |

| `ldr:ro` | Takes the process handle |
| `hid` | Input: the applet resource and its shared memory, which takes the size of its first mapping (0x40000 bytes in the sample, as on the Switch 1). siicl writes the npad part of it, measured from the SDK's npad reader: one connected full-key controller as player 1, with a new state every 1/60 s of guest time (no button pressed, or what `--input` holds), and the npad condition with the hold type the game sets (without it, the SDK's GetNpadJoyHoldType fails and the controller-support applet's client aborts). SetSupportedNpadStyleSet and SetNpadJoyHoldType keep their values for the Get commands. The vibration device list (command 203) and the Switch 2's commands 213 (SendVibrationValue) and 3112 (StartJcms, the mouse sensor of a controller) return success. |
| Graphics supervisor | Reached with ISelfController GetGraphicsSupervisor, not through `sm:`. Its sessions include the display library's. See below. |
| `nvsrv` | The GPU driver service, handed out by the graphics supervisor. It speaks the commands of the Switch 1's `nvdrv`. See [The GPU driver](#the-gpu-driver). |

### The graphics supervisor

The Switch 2 SDK boots its graphics system (`nn::gs::sdk::BootGraphicsSystem`) through a graphics supervisor. The applet's ISelfController command 2000 (GetGraphicsSupervisor) hands out a session for it as a copied handle. The supervisor and the sessions it hands out speak TIPC, and their clients in the SDK write the messages by hand. No public documentation describes the commands, so siicl names them by number. This is what siicl has learned from the client code, in the order the sample sends the commands. "Handle" means one handle in the response, which the client reads before the result.

Supervisor:

| Command | Sent by | Request | Response |
|---|---|---|---|
| 4 | `nn::gsv::BootWithRemoteMemory` | The process ID, a u64 (0x8000000000000006 in the sample), zeros; a copy of the process handle | Result |
| 11 | the same | A copy of the process handle | Result |
| 101 | the same | Nothing | Result |
| 1501, 1502 | `nn::gsv::shim::detail::InitializeInterModuleImageContext` | Nothing | Result |
| 1402 | `nn::nvsrv::BootWithRemoteMemory` | Nothing | Handle: a session for the GPU driver service, `nvsrv` |
| 201 | `BootGraphicsSystem` | Nothing | Result |
| 202 | the same | Nothing | Handle: a session (see below) |
| 204 | the same | Two transfer memories (copied): 0x1000 bytes the game keeps read and write, and 0x2000 bytes it keeps read-only; arguments 1, 0x1FF and their two sizes | Two moved handles: the doorbell event the SDK's syncpoint library signals, and the reply event it waits on. The header and the syncpoint values go in the read-only memory |
| 115 | `nn::gs::sdk::BootNativeMemoryManagement` | Memory block mode bits (2 in the sample) | The mode bits granted, as a u64 after the result. `CreateNativeMemory` tests bit 1. siicl grants what was asked. |
| 1101, 1102 | `nn::gs::sdk::BootGraphicsFrameManagement` | Nothing | Result |
| 497 | `nn::gpu::sdk::BootWithRemoteMemory` | A u64 (4 in the sample) | Handle: a session (see below) |
| 401, 402, 301 | `BootGraphicsSystem` | Nothing | Result |
| 434 | NVN's device setup | A u32 (1 in the sample) | Result |
| 305 | the same | Two u32s (0x20000 and 3 in the sample) | Handle: a session for the display library, `nn::vi2` |
| 1201 | `nn::chat::gsv::Initialize` | Nothing | Result |
| 1202 | the same | Nothing | Handle: a session for the chat library (see below) |
| 1203 | the chat library's finalization | Nothing | Result |
| 601 | `nn::camera::sdk::CreateCameraContext`, from `nn::camera::Initialize` | Nothing | Result |
| 602 | the same, after 601 | A u64 (1 in the sample) | Handle: a session for the camera service (see below) |
| 603 | the same when 602 fails, and `nn::camera::sdk::DestroyCameraContext` | Nothing | Result |
| 1510 | the window system's image setup | An image preference of 16 u32s (0, a version, (width - 1) and (height - 1) as two u16s, a format code, a usage mask, flags, zeros) and a u32, probably the number of images | The size and the alignment the image's memory needs, two u64s after the result. The client raises the alignment to at least 0x1000 and rounds the size up to it. siicl answers for 4 bytes a pixel in the GPU's block-linear layout (the height rounded up to 128 rows) and a 4 KiB alignment, until it knows the formats. The window system checks each image of a window against this answer: it refuses the window when the image's memory pool is smaller than the size, or when the image's offset in the pool is not a multiple of the alignment. The sample puts its window images one page into their pools, so the alignment is a page at most. |
| 435 | the window system's insert-texture, for each window image (the SDK's native image size calculation) | The same arguments as command 1510, with 1 in the version word | The size of the image's memory, one u64 after the result. The client makes the image from the game's memory with this size. siicl answers the size it answers to command 1510. |
| 111 | `nn::gs::sdk::CreateNativeMemoryWithGpukMemHandle`, for each window image | A byte (a kind, 3 in the sample) and a u64 at the fourth byte, the size | A u32 after the result, the number the client names the native memory object by. siicl numbers them from 1. |
| 423 | the same, next | The number from 111, the memory's address and size (two u64s at the fourth and twelfth bytes), the GPU driver's handle of the memory (a u32), the memory's offset in it (a u64) and two zero u64s | Result |
| 429 | `nn::gpu::sdk::CreateNativeImageArray`, for each window image | The image preference of command 1510 (1 in the version word), a u32 (1 in the sample, probably the number of layers) and the native memory's number from 111 | A u32 after the result, the image's number. siicl numbers them from 1. |
| 315 | the window system's insert-texture, after 429 | The image's number from 429 and a u32 (1 in the sample) | Result |
| 114 | `nn::gs::sdk::CreateNativeMemory`, after 111, for native memory in the game's own memory | The number from 111, the memory's address and size (two u64s at the fourth and twelfth bytes), a u64 (2 when the client asks for uncached memory, 0 otherwise) and a zero u64 | Result |
| 901 | the video codec library's setup | Nothing | Result. An error here makes a game's movie player abort. |
| 906 | the same, next | 16 bytes | Handle: a session for the video decoder (see below) |
| 1001 | `nn::codec::video::detail::InitializeServerContext` | Nothing | Result |
| 1002 | the video codec library, after the decoder's session | Nothing | Handle: a session whose commands are not known yet |
| 991 | a movie library's `VideoDecoderBuffer::CalculateBufferRequirement` | 64 bytes describing the decoder (the second u64 holds the width and height less one, 16 bits each), then a u32 | The size and the alignment of the decoder's buffer, two u64s after the result. siicl answers four frames of 12 bits a pixel, with the width and height rounded up to 64, in 64 KiB, and a 4 KiB alignment. |
| 911 | `VideoDecoderBuffer::Initialize`, after it binds the buffer's native memory (114) | The 64 bytes of 991, a u32 and the native memory's number | A u32 after the result, the number the client names the buffer by. siicl numbers them from 1. |

The session from 202: command 1 returns a u32, which must be below 0x400; command 21 sends it back, capped at 63. siicl answers 63. The SDK's syncpoint library also waits for sync points through it:

- Command 22 takes a slot below 16 and returns the slot's event (a copied handle), which a movie library's `VideoDecoderEventManager` registers.
- Command 103 (`nn::syncpt::sdk::TryWaitSyncPoint`) takes a sync point's number and returns its value (a u64) and a byte; with the byte 0 the client compares the low 32 bits with the value it waits for. siicl answers the GPU channels' value.
- Command 201 (`nn::syncpt::sdk::RequestSyncPointEvent`) takes a slot, a sync point as a u32 and a u64, and a byte: the slot's event is to be signaled when the sync point reaches the value. siicl's GPU work has finished by the time it is submitted, so siicl signals the event at once if the sync point has reached the value, and otherwise after the submit that reaches it.
- Command 202 takes a slot and cancels its request, before a new one. siicl forgets the request and clears the slot's event.

The session from 906 (the video codec library, `nn::codec::video`): command 1 (`CreateVideoDecoderService`) returns a decoder's session (`nn::codec::video::ipc::VideoDecService`), with these commands, in the order a decoder of AV1 video sends them:

- 201 (`nn::codec::InitializeAv1DecoderByTransferMemory`): the decoder's work memory as a copied transfer memory, its size as a u64 and four u32s.
- 101: the width and height as u32s, the frame rate, more settings and a 10-byte A buffer.
- 3: returns an event (a copied handle), which the client attaches as a system event.
- 6 (`nn::codec::StartAv1Decoder`): nothing.
- 311 (`nn::codec::RegisterAv1DecoderBuffer`): the number 911 gave a buffer (a u64) and a zero u64. The client keeps the two u64s after the result with the buffer. siicl answers the number and 0.
- 314: a buffer given back, its number (a u32), a zero u32, the two u64s of 311 and a zero u64; the client keeps the two u64s of the reply again. siicl answers the two it was sent.
- 109 (`nn::codec::SubmitAv1DecoderInputBuffer`): a u64 at the fourth byte, the time stamp in microseconds (an unaligned u64 at the twelfth byte), a byte, and the compressed input in an A buffer. The client returns the u64 after the result to its caller. siicl decodes nothing yet: it numbers the inputs from 1 and signals the event of command 3.

The session from 1202 (its client is `nn::chat::gsv`): command 1 returns a u32, which must be below 0x400, and command 11 sends it and returns an event, which the client attaches as a system event and polls. siicl answers 0 and never signals the event. Command 103 sends a short name (up to 8 bytes) and the index of a slot the client takes from its own bitmap; the client reads only the result.

The session from 602 (its client is a CMIF proxy of `nn::camera::UserInterface`, so unlike the others it speaks CMIF):

- Command 3 (from `nn::camera::Initialize`) sends a 16-byte name, "Default" padded with zeros, and returns a u64 the library keeps as its client number. The client also accepts one error code here and goes on uninitialized. siicl answers success and the number 1, as a console whose camera service is there with no camera in use.
- Command 21 (from `nn::camera::GetDeviceConnectionChangedEvent`) sends the client number and returns an event, which the client attaches as a system event. siicl never signals it: no camera is connected.
- Command 29 (from `nn::camera::QueryDeviceConnection`) sends a 40-byte device request and the client number, and returns only a result. The library passes three error codes back to the game instead of aborting; one of them (camera module 452, description 3) means that no camera is connected, and the game then gives up on the camera. siicl answers that.

The session from 497 (its clients are in `nn::gpu::sdk`):

- Command 11 returns a range of bit positions, low then high. The client makes a 64-bit mask of the bits from low to high. siicl offers 0 to 63.
- Command 12 takes an index and returns that index's event. Index 1 is GPU address space 1's sync event: the client waits on it after each change to the address space.
- Command 21 takes an index. The client then waits on that index's event, so siicl signals it at once.
- Command 22 returns a session for the GPU memory manager (below).
- Command 33 takes an index and returns a u32 the client uses as a count. siicl answers 1.
- Command 41 comes from `nn::gpu::sdk::CreateGraphicsDevice` with a device name ("NvRmGpu"), and returns a byte the client keeps. siicl answers 0.
- Command 203 takes a name ("Gpu") and returns three u64s: whether there is a range (it must be below 5; 0 means none), then the range's lowest and highest GPU address. The SDK keeps it as the user partition of the GPU address space (`GetUserPartitionGpuAddressMin` and `Max`). NVN reserves the GPU addresses that mirror the CPU's there (0x8000000 to 0x8000000000) and then allocates more, so siicl gives 0x8000000 to 0xA000000000.
- Command 202 takes an index and returns two u64s, which the SDK keeps as the supervisor's partition (`GetGsvPartitionGpuAddressMin` and `Max`). siicl gives the rest of the game's range, 0xA000000000 to 0xC000000000.

The GPU memory manager, from the 497 session's command 22:

- Command 101 comes from `nn::gpu::sdk::CreateGpuAccessibleMemory`: the first and last address of the memory. It returns a u32 memory handle.
- Command 211 comes from `nn::gpu::sdk::NormalMapGpuMemory4K`: the address space's index, the first and last GPU address, the memory handle, the offset into it, then permissions, cacheability and flags. The client then waits on that address space's sync event. siicl records the mapping (`siicl.services.gfx.GpuMemory`, which turns GPU addresses back into CPU addresses) and signals the event. In the sample the GPU address equals the CPU address.
- Command 212 comes from `nn::gpu::sdk::NormalModifyMemoryKind4K`, which the SDK calls in place of Linux `nvgpu`'s mapping-modify ioctl ('A' 12) of an address space: the address space's index, the first and last GPU address, the memory kind to use when the GPU can compress the range, the kind to use when it can't, a flag byte and an event index, each byte in a u32 slot. It returns a byte, the kind that was applied. NVN calls it for a texture in a compressible memory pool whose kind differs from the device's default, such as a render target, and gives the texture its GPU address only when it succeeds. siicl compresses nothing, so it answers the second kind and leaves its mappings as they are.
- Command 213 undoes 211: the address space's index, the first and last GPU address, a flag byte and an event index. siicl removes the mappings in the range, splitting those that cross its ends, and answers the size of the range.
- Command 102 undoes 101: the memory handle and an event index. siicl forgets the handle and its mappings.
- Command 214 comes from `nn::gpu::sdk::CreateSparseRegion`: the address space's index, the first and last GPU address of the region, the log2 of its page size, the page table allocation mode, a byte of the address space's description, the sync flag and the index of the sync event. A sparse region reserves GPU addresses with no memory behind them. NVN makes one for each virtual memory pool.
- Command 216 comes from `nn::gpu::sdk::ExecuteSparseMapRequests`, which puts memory behind a sparse region: NVN's `nvnMemoryPoolMapVirtual` reaches it through NvRmGpu's remap. The request holds a u64 (1), the address space's index, the size of one request as an unaligned u64 (0x28), the sync flag byte and the index of the sync event. The requests are in an A buffer. Each is the GPU address, the size, four bytes (the last is the memory kind), a u32, the memory handle (0 unmaps), a u32 and the offset into the memory. The client gets a result byte for each request in a B buffer, and reads a u64 after the result, the number of requests carried out. siicl maps each request as command 211 does, and answers 0 for each, or 1 for a request that names memory the game has destroyed, which leaves the region as it was (the failure value is a guess). A game can map one physical pool behind several virtual pools, each with its own memory kind.
- Commands 212, 213, 214, 216 and 102 signal the event of the index they are given, as command 211 does.

The display session from 305:

- Command 3 returns a u32 below 8, and command 1 a u32 below 0x400. siicl answers 1 to both.
- Command 5 returns the highest slot of the timestamp recorders, below 8. The client passes it to command 51 and uses the slots up to it. siicl answers 7.
- Command 11 takes a u32 and returns an event, which the client polls until it is signaled. siicl hands it out already signaled.
- Command 21 returns a result.
- Command 31 takes a u32 and returns an event, which the game resets.
- Command 101 takes a display name ("default") and a u32.
- Command 263 takes a display name ("default") and returns a result.
- Commands 269, 265 and 267 take a display name and a u32, an id the client allocates from a bitmap and frees again when the result is an error. The client has just fetched command 31's event for the same id. The SDK sends them when the game first asks for the display's largest buffer resolution and reads only the result, so they look like subscriptions to changes of the display's properties. siicl accepts them.
- Command 201 creates a layer: the client's layer handle (a u64) and two ids that the client allocates. It later drains the layer's events by the second id.
- Command 212 takes the layer handle and returns a u64, the bitmask of the layer's free frame slots. Before the client draws a frame it takes the lowest set bit that it doesn't hold already. While the mask has none, it waits up to a second on the event of command 11 and asks again, so an answer of 0 keeps the game from drawing. siicl queues no frames and answers four free slots; how many the console has is unknown. The command that presents a frame gives the slot back and returns the new mask; siicl doesn't have it yet.
- Command 251 attaches the layer to an endpoint, named in 8 bytes.
- Command 351 takes the layer handle and two u32s. The SDK's `SetLayerNextExtendedSwapInterval` sends it, so they are the swap interval of the layer's next frame. The window sends it just before it presents a frame, when the game has changed the interval.
- Command 53 reads a timestamp recorder: the slot (a u32, below the count of command 5), a u64 mask of the timestamps the client wants, one bit each, and the capacity of a B buffer in u64s. The client expects one u64 per set bit, in bit order. After the result it reads a u64, the bytes written, and a u8, which is 1 while the recorder still waits for some timestamps; then it asks again later. The SDK's frame history sends it for the frames the window has presented. siicl stamps them all with the current guest time in nanoseconds.
- Command 229 presents a frame; the SDK's `NativeWindow::Present` sends it. The request holds the layer handle, the frame slot (a u8), the timestamp-recorder slot of the frame (a u32, which command 53 reads later), 64 bytes of present parameters (with the image size as width - 1 and height - 1, two u16s at offset 4) and the 16-byte sync handle of the rendering. The reply holds a u64, which the client stores as the layer's free frame slots, and 16 bytes, which it keeps with the frame as the fence that releases the slot. siicl answers all slots free and hands back the rendering's own sync handle. With `--gpu vulkan` it also saves the presented image as `frames/frame-NNNN.png` in the boot's output folder (`--frames` and `--frame-step` choose how many), after it removes the frames of earlier boots there, the files named `frame-`, digits and `.png`: the window image the GPU wrote last, as the Vulkan backend has it, or, when the GPU has written none, the image read from the game's memory. The window images are the ones command 315 registered, in the game's memory that command 423 bound them to. A present names the image's width and height, and siicl saves that part of it from the top-left corner, opaque: the display shows a window image without its alpha, which a game may leave at 0. With `--window` siicl also shows that part in a window (through Xlib on Linux, which needs an X display, and Win32 on Windows), at most a few times a second of wall time, since reading an image back takes longer than a frame. A frame replaces a file or link of its name rather than writing through the link. To follow a frame back through the passes that made it, set `SIICL_GPU_TRACE` to a folder outside the repository (siicl refuses one inside it, and one whose `trace.log` is a link): the Vulkan backend then writes `trace.log` there, with a line for each clear, draw and present that names the targets, the state, the programs and the textures sampled. A draw it skips gets its targets and the memory they map to, its viewport, scissor and programs, and each texture the bytes of its memory that aren't zero. A dispatch gets its QMD's program, grid, block and constant buffers, the instructions of its program that read or write memory, and each texture and image the program reads: its texture header as the dispatch read it, and whether siicl rendered that surface, since the guest memory of a rendered surface doesn't hold what the GPU drew. A copy of the copy engine gets its ends, and the rendered surface each is in. `SIICL_GPU_TRACE_FROM` names the first present with lines in the log (counted from 1; all of them when it is not set), which keeps the log of a long boot small. For the presents `SIICL_GPU_TRACE_PRESENTS` names (windows of `first-last` or one number, separated by commas, such as `1,30-32`; the first present when it is not set), it also writes each render target as a PNG when a pass stops writing it, each texture when it is uploaded and both images of a scaled copy, with the minimum, mean and maximum of each channel in the log, over the whole image and over its centre. In those presents the line of each draw carried out also names the constant buffers its programs read. A trace that can't write, such as on a full disk, stops and says so among the Vulkan backend's notes, and the boot goes on.
- Command 111 shows the layer on a display: the display's and the endpoint's names, of 8 bytes each, and the layer handle.

After command 204, the SDK's syncpoint library checks a header that the supervisor writes at the start of the read-only transfer memory, made of 32-bit words: 1, a word the library keeps, the number of syncpoints (fewer than 64 * 63), then five offsets. Three point into the read-only memory: the syncpoint values (a u64 each), the summary bits the supervisor acknowledged and the request bits it acknowledged. Two point into the read-write memory: the client's summary bits (one per group of 64 syncpoints) and its request bits (one per syncpoint). To wait for a fence, the library reads the syncpoint's value. If it has not reached the fence, the library flips the syncpoint's request bit and its group's summary bit, signals the doorbell, and waits on the reply event until the acknowledged bit equals its request bit. Then it reads the value again. siicl lays out 256 syncpoints so that the arrays don't overlap. It keeps the values current from the GPU channels' syncpoints after each submit, and on the doorbell it copies the request bits into the acknowledged ones and signals the reply. Closing the game's handles to the transfer memories does not give the pages back, because the supervisor still holds them, as on the console.

### The GPU driver

`nvsrv`, the GPU driver service, speaks CMIF and uses the commands of the Switch 1's `nvdrv` (`siicl.services.nv`): Open (a device path), Ioctl, Ioctl2, Ioctl3, Close, QueryEvent, SetAruid and SetGraphicsFirmwareMemoryMarginEnabled. Ioctl request numbers have the Linux layout (direction, size, type, number). siicl finds a device's handler by type and number, because argument sizes differ from the Switch 1. An unknown device or ioctl ends the run, with its request and input in the message.

`/dev/nvhost-ctrl-gpu`:

- 'G' 5, GetCharacteristics, with a 0xE0-byte argument: the buffer size and address, then a 0xD0-byte characteristics structure (0xA0 bytes on the Switch 1). Up to 0x70, the structure has the Switch 1 fields (Linux `nvgpu`'s `nvgpu_gpu_characteristics`). NVN combines the architecture and implementation into a chip ID and looks it up in its table of supported chips: 0x17E is "GA10F", the Switch 2's GPU (the table also has the Switch 1's 0x12B and 0x12E). siicl describes architecture 0x170, implementation 0xE, and the Ampere engine classes (3D 0xC797, compute 0xC7C0, channel 0xC76F, copy 0xC7B5). At 0x70 come nine signed 16-bit values that NVN compares like `nvgpu`'s interface levels (the last ioctl number of each driver interface). It refuses a value at 0x78 below 6, and turns features on above 7, 0xA, 0x12, 0x1F, 0x24, 0x26 and 0x2A. siicl gives 0x40 to all nine. From 0x13 on, NVN maps its SMs with the VsmsMapping ioctl. The flags turn on timeslice groups (bit 8), syncpoint addresses (bit 26, see 'A' 11), changes to a mapping's memory kind (bit 34, `nvgpu`'s SUPPORT_MAPPING_MODIFY, which NvRmGpu requires before it sends gsv's GPU memory command 212; without it NVN's texture setup fails for render targets and their GPU address stays 0), remaps (bit 35, SUPPORT_REMAP, which gives NvRmGpu's device information a batch of 256 remap operations; without it the batch is 0, so `nvnMemoryPoolMapVirtual` sends no operations and a virtual memory pool never has memory behind it) and the 2D, 3D, compute and inline-to-memory classes (bits 40 to 43), and the SM version is 8.8.
- 'G' 6, GetTpcMasks: one GPC with six TPCs.
- 'G' 1 and 2, the zcull context size and zcull information: what emulators of the Switch 1 answer for its GPU.
- 'G' 19, VsmsMapping: a (GPC, TPC) byte pair for each SM in the second output. siicl spreads the SMs over the six TPCs.
- 'G' 31, GetEngineInfo as in Linux `nvgpu`: 16-byte entries for the graphics engine, its copy engine and an asynchronous copy engine.
- 'G' 28, GetGpuTime as in Linux `nvgpu`: the GPU's timestamp in nanoseconds and a reserved u64. siicl answers the guest time, which the semaphore releases also stamp.
- QueryEvent hands out an event for each fd and event number.

`/dev/nvhost-as-gpu`, a GPU address space:

- 'A' 9, InitializeEx: flags (bit 2 asks for one range shared by small and big pages), the big page size (0 for the default, 128 KiB), and the range of GPU addresses.
- 'A' 8, GetVaRegions: with a shared range, siicl reports small (4 KiB) and big pages over all of it. Otherwise it reports small pages below the split the game asked for, or below 16 GiB, and big pages above. Ioctl3 also returns the regions in its second output.
- 'A' 1, BindChannel as in Linux `nvgpu`: the fd of a channel that uses the address space.
- 'A' 11, GetSyncRoMap as in Linux `nvgpu`: the GPU address of the read-only syncpoint shim, the size of each syncpoint's part (4 KiB) and the number of syncpoints (192). siicl puts the shim at the top of the range. NvRmGpu asks for it only when characteristics flag bit 26 (SUPPORT_SYNCPOINT_ADDRESS) is set; without it, NvRmGpu can't find a syncpoint's GPU address and aborts.

The SDK keeps its own model of each GPU address space (`nn::gpu::sdk::util`'s "virtual machine"). It answers AllocSpace and the other address-space ioctls itself, within the partitions the supervisor reported, and sends only some of them to `nvsrv`.

`/dev/nvhost-ctrl`, the host1x control device: the game opens it, and siicl answers none of its ioctls yet.

`/dev/nvhost-tsg-gpu`, a task scheduling group (TSG): channels the GPU schedules together. Each open makes a new group. Its ioctls have the numbers of Linux `nvgpu`'s TSG ioctls (type 'T'):

- 'T' 1, BindChannel, a channel's fd, and 'T' 11, BindChannelEx, a channel's fd and its subcontext. NVN uses the second when the TSG interface level allows it.
- 'T' 2, UnbindChannel.
- 'T' 8, 9 and 13: the runlist interleave, the timeslice in microseconds and the L2 ways kept for evict-last data. siicl stores them. 'T' 10 reads the timeslice back; before the game sets one it is 1024 µs, siicl's choice.
- 'T' 7, EventIdControl: accepted.

`/dev/nvhost-gpu`, a GPU channel. Its ioctls have the Switch 1's numbers (type 'H', and 'G' for user data):

- 'H' 32: the runlist the channel runs on, an ID from GetEngineInfo. NVN sends it only at interface level 0x20 or higher.
- 'H' 26, AllocGpfifoEx2: the number of GPFIFO entries, jobs in flight and flags, as in Linux `nvgpu`. It returns a fence, made of the channel's syncpoint and its value. siicl hands out syncpoints from 1, at value 0.
- 'H' 9, AllocObjCtx: an engine class and flags. It returns an object ID; siicl numbers the objects of each channel from 1.
- 'H' 12, SetErrorNotifier: an offset, a size and an nvmap handle. siicl records them; its channels never fault.
- 'H' 3, SetTimeout (milliseconds), 'H' 13, SetPriority, 'H' 11, ZcullBind (a GPU address and a mode), and 'G' 20 and 21, SetUserData and GetUserData: siicl stores them.
- 'H' 31: two u32 whose shape and values match Linux `nvgpu`'s SET_PREEMPTION_MODE, a graphics mode and a compute mode. The meaning is inferred.
- 'H' 27, SubmitGpfifo. NVN sends it through Ioctl2: the 0x18-byte argument holds an unused GPFIFO address, the entry count, flags and a fence, and the 8-byte GPFIFO entries come inline in the second input (through Ioctl they follow the argument). The flags are the Switch 1's: bit 0 waits for the fence first, bit 1 has the driver add a syncpoint increment of 2, bit 2 marks the current entry format, and bit 8 adds the fence's value to the increment (the pushbuffer increments the syncpoint itself). siicl runs no GPU work yet: it counts the work as finished, advances the channel's syncpoint by the increment at once and returns the channel's syncpoint and its new value as the fence. It reads each entry's pushbuffer words through the GPU memory mappings and logs a summary per submit: the entries, the words, and the number of writes to each method of each class (`siicl.gpfifo` describes the format). It also performs the semaphore releases in the words, because the game waits for them: the host class's SEMAPHOREA-D and SEM_EXECUTE, the 3D class's report semaphore (0x1b00-0x1b0c) and the copy engine's LAUNCH_DMA semaphore. Each writes its payload to GPU memory, alone or with a timestamp of guest time, and a report of a counter siicl does not keep writes zero. The sample's first submits each end with a 3D release of a frame number to a buffer that one of its threads polls, with a second one-word 3D release to GPU address 0, which nothing maps, and with a host release.

`/dev/nvhost-prof-gpu`, the GPU profiler: Open fails, as on a retail console.

SVC 0x80, SetGpuMemoryAttribute (an address, a size, a mask and a value): siicl records the bits for the range. switchbrew does not say what they mean.

In the sample, NVN's device setup now opens the GPU device and the address space, reserves the CPU mirror, creates and maps two areas of GPU memory, and then undoes it all and aborts. The step that fails comes after the mappings and does not show in the log yet.

With these answers, `BootGraphicsSystem` finishes in the sample, and the game goes on to initialize input (`hid`).

Three more applet answers the graphics and camera setup need:

- IApplicationFunctions command 210 (20.0.0+, no name on switchbrew) hands out the event that `nn::oe::GetOperationMode` checks before it uses its cached mode. The check retries on every error except a timeout, so the handle must be a real event, or the game loops for ever.
- IGraphicsScalingParametersFunctions command 10 returns a u32 that `nn::oe::GetCurrentGraphicsScale` turns into a scale: 10 is 0, 20 is 1, 30 is 2, and anything else aborts. siicl answers 10.
- ICommonStateGetter command 650 (`nn::applet::BeginUsingCameraResource`, called before the camera library is used) sends nothing and returns only a result, which the SDK aborts on if it is not success. siicl answers success.
- ICommonStateGetter command 651 (`nn::applet::EndUsingCameraResource`, the pair of 650) likewise sends nothing and returns only a result. siicl answers success.
- Camera `UserInterface` command 4 (`nn::camera::Finalize`) sends the client number from command 3 and reads only the result. siicl answers success.

### Scripted input

The game reads player 1 from the npad part of the hid shared memory, which `siicl.services.hid` writes. Measured over the first 30 s of the sample's boot, the game reads the style set (u32) at the start of the entries of players 1 to 8, polls the full-key ring of player 1 about once a frame, and reads the header of the touch-screen ring and of player 1's six-axis ring, which stay empty. It reads no other npad's ring and no ring timestamp. Its reader takes the newest states of the ring, as many as the ring's count up to what it asks for, and checks that their sampling numbers go down by one. A state counts as connected by bit 0 of its attributes. The buttons word has the Switch 1 bits: the SDK's reader clears Down when Up is held and Right when Left is held, which places the d-pad bits.

A timer of the process (`Process.every`) writes a new state of each controller every 1/60 s of guest time, as the console samples its controllers, so the sampling numbers advance from the start. A state of player 1 carries what the input script holds at that time; a controller without a script holds nothing.

`--input SPEC` gives the script: items separated by commas or spaces, each of them one of

- `NAME@START+DURATION`: hold a button from START seconds of guest time for DURATION seconds. Without `+DURATION`, it is held for 0.1 s (6 states). The names, in any case, are `A B X Y L R ZL ZR`, `PLUS` (or `START`), `MINUS` (or `SELECT`), the d-pad's `UP DOWN LEFT RIGHT`, `LSTICK` and `RSTICK` (a stick pressed in), and the stick directions `LUP LDOWN LLEFT LRIGHT RUP RDOWN RLEFT RRIGHT`;
- `AXIS=VALUE@START+DURATION`: tilt a stick axis, `LX LY RX RY`, to VALUE from -1 to 1 (y is positive up; 1 is 0x7fff). A tilt past half way also holds the stick's direction, which the console reports as a button too.

Items that overlap add their buttons; for an axis, the last item wins. A time is guest time since the boot started (the `seconds` column of `boot.log`), so a script that suits one CPU backend suits the other. `siicl boot` refuses a spec it cannot parse.

### The time shared memory

The Switch 2 SDK reads the clocks from a 0x1000-byte shared memory. Each value has a 32-bit counter and two copies, and the low bit of the counter says which copy is current:

| Offset | Value |
|---|---|
| 0x00 | The steady clock's base time and source ID, as on the Switch 1 (copies at 0x08 and 0x20) |
| 0x38 | The user system clock's context: offset in seconds, steady time point, source ID (copies of 0x20 bytes at 0x40 and 0x60) |
| 0x80 | The network system clock's context (copies at 0x88 and 0xA8) |
| 0xC8 | Whether the user clock corrects itself automatically (bytes at 0xCC and 0xCD) |
| 0xD0 | The steady clock's adjustment, new on the Switch 2 (copies of 0x38 bytes at 0xD8 and 0x110): base (ns), multiplier, shift, offset (ns), bound, source ID |

The SDK computes the steady clock as the time since boot plus ((time since boot − base) × multiplier >> shift) + offset. The adjustment is capped at the bound when the multiplier is not negative, and kept at least the bound when it is negative. The SDK rejects a source ID of zero. A system clock's time is its offset plus the steady clock's time, and its source ID must match the steady clock's. This layout was read from the SDK's time library in the sample.

### The romfs

A NUP container stores the romfs as separate files, but a game reads its romfs as one RomFS image. `siicl.romfs` builds the image's header and tables in memory, in the standard layout (see switchbrew's RomFS page), and reads file data from the container only when the game asks for it.

## The boot log

The log has these parts, in this order:

1. The modules, with their address ranges and module IDs.
2. The memory map: each mapped range with its permissions, memory state and what it holds.
3. The main thread: handle, entry point, stack top, thread-local storage, priority and core. Then the CPU backend, and how many counter reads the loader changed for it.
4. One line for each SVC: the guest time in seconds, the thread number, the SVC with its arguments, and its result. For example:
   - `0.066837 t0  GetInfo(HeapRegionAddress, handle=0xffff8001, sub=0x0) -> ok, 0x2000000000`
   - `0.000001 t0  QueryMemory(address=0x0) -> ok: 0x0+0x8000000 free ---`
5. Why the run ended, with the address as a module and offset, such as `sdk+0x1a44ec`. The reasons are:
   - unimplemented: an SVC or GetInfo type siicl does not implement yet
   - crash: a fault, an undefined instruction, a BRK, or an SVC the NPDM does not allow
   - break: the game called Break (calls that only notify do not end the run)
   - exit: the game called ExitProcess
   - deadlock: every thread waits, and none has a timeout
   - time: the time limit was reached
6. For the thread that ended the run, its registers X0 to X30, SP and PC, and a backtrace: the stop address, the link register if it points into a module, then the return addresses found by following the frame pointers (X29) up the stack. Each address the modules' dynamic symbol tables name gets the function's name (`siicl.symbols`, demangled with `c++filt` from `aarch64-linux-gnu-binutils`).
7. Every thread with its state and where it is.

   A line that repeats (the same SVC, arguments and result from the same thread) is written once, followed by a count, such as `(the line above 4 more times)`.
8. With `--stub-unknown`, the service commands and services answered without being implemented.
9. How many times the game called each SVC.

Service requests appear as SendSyncRequest lines with the service, the command and what it did, for example `SendSyncRequest(handle=0xb0012) fs IStorage Read(romfs, offset 0x0, size 0x50)`. The game's own log messages appear as `lm ILogger Log` lines.

The log describes the game's code, so it must stay outside the repository like any other output from a dump.
