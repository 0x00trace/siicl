# Roadmap

siicl's goal is to run the sample, a dump of a Switch 2 game from its owner's console, natively on Linux and on Windows with 1:1 parity with the console: the same images, the same frame rate and frame pacing, the same sound and the same response to input, from the start of the game to its end. This roadmap divides the work into seven milestones, from the research tools that came first to that parity. Each milestone is a list of stages. Each stage is a stack of pull requests, and it ends at a point that both the tests and the sample can check.

![The stages of each milestone, by status. The stage tables below give the same information.](roadmap.svg)

## Parity with the console

Parity is measured against the console, not judged by eye. siicl reaches it on a route through the game when every measure below is within its limit. The limit for each measure is the difference between two recordings of the same route on the console: a difference that the console shows between two of its own runs can't be told apart from a difference that siicl makes.

| Measure | How it is measured | Parity |
|---|---|---|
| Images | Frames that siicl saves, and frames captured from the console's video output at the same resolution, compared where both show the same scene | The differences are within the limit |
| Frame rate and frame pacing | How long each frame stays on the display, from siicl's present times and from the capture | The same rate, and each frame held for the same number of display refreshes |
| Sound | The mixed audio output, recorded from both | The differences are within the limit |
| Response to input | The time from a button press to the first frame that shows its effect, measured end to end with the same display | No longer than on the console |
| Game logic | One input script played on both, from the same save data | The game reaches the same states |
| The whole game | A person plays the game from its start to its end | Every part of the game works, and a session of several hours runs without a crash |

The reference recordings come from the console itself: video and audio through a capture device, and later the input of a device that plays an input script on the console as a controller. They are game content, so they stay outside the repository, like the dumps.

Out of scope for the whole roadmap:

- Games other than the sample. Much of the work applies to other games too, but they aren't tested until the sample is complete.
- Changes that make the game look or run better than on the console, such as a higher resolution or a higher frame rate. They can follow parity, as options that are off by default.
- Online play, local wireless play between consoles, voice and video chat, and other features that need Nintendo's servers or a second console.

## Milestones

The milestones are numbered in the order they are expected to finish. Work for a later milestone can start earlier when it doesn't depend on the milestones before it, as the CPU backend of milestone 4 did.

| Milestone | Goal |
|---|---|
| [0. Groundwork](#milestone-0-groundwork) | Read the dump, and measure what the game needs from the CPU, the operating system and the GPU |
| [1. The first frame](#milestone-1-the-first-frame) | The game boots and presents its first frame |
| [2. The title screen](#milestone-2-the-title-screen) | The game draws its title screen with its own shaders and textures |
| [3. In game](#milestone-3-in-game) | The game is played from an input script into its gameplay, with sound and save data |
| [4. Real time](#milestone-4-real-time) | The game runs at the console's frame rate on the reference host, and a person can play it |
| [5. The whole game](#milestone-5-the-whole-game) | Every part of the game works, from its start to its end |
| [6. Parity with the console](#milestone-6-parity-with-the-console) | Measured on recorded routes, siicl matches the console |

The reference host is the machine the measurements in these documents are made on: a Ryzen 9 9900X CPU and an RTX 5080 GPU. It runs Windows 11, with Linux in WSL2. In WSL on this machine the only Vulkan driver is Mesa's lavapipe, which renders on the CPU: its images are right but slow. siicl now runs natively on Windows too (milestone 4 stage 5, in progress), with its draws on the RTX 5080: there a boot of the sample runs 37 seconds of guest time in 3.7 minutes, where it takes 32.6 minutes on lavapipe in WSL. Such a boot is now bound by siicl's own Python code on one CPU core, while the GPU is almost idle. GPU speed and frame times are measured on Windows.

## Keeping this roadmap up to date

- The stage tables are the record of the work. The last column of each gives the stage's status: `Done`, `In progress` or `Planned`.
- A pull request that starts or finishes a stage changes the stage's status in the same pull request. When the boot of the sample gets further, the pull request also updates the progress note of the current milestone: its first paragraph, after "Progress on the sample:", sums up in a few sentences how far the boot gets, and the paragraphs after it give the account.
- When work shows that a stage is missing, is too large, or belongs to another milestone, a pull request of its own changes the tables, with a `docs(roadmap)` commit.
- `uv run siicl roadmap` draws [roadmap.svg](roadmap.svg) from the stage tables. `tests/test_roadmap.py` fails when the drawing doesn't match the tables, and when a table doesn't have the form the drawing reads: a `## Milestone N: name` heading, a `### Stages` table under it, stage names of the form `N. name` in the first column, and the status in the last.

## Milestone 0: groundwork

Before any of the game runs, tools that read the dump and measure what the game needs.

### Stages

| Stage | Work | Done when | Status |
|---|---|---|---|
| 1. Dump formats | Readers for the NUP container (`siicl info`), the NSO executables, the process descriptor (NPDM), the romfs and the VZIP archive that holds the game's data (`siicl vzip`). See [nup-format.md](nup-format.md) and [vzip-format.md](vzip-format.md). | Tests read synthetic containers and archives. `siicl info` and `siicl vzip` read the sample. | Done |
| 2. Code scanner | `siicl scan`: the architecture features, SVCs, system registers and services that the game's code uses, and the ones its process descriptor allows. | Tests scan synthetic code for each feature. The scan report of the sample lists what milestone 1 has to implement. | Done |
| 3. Shader decoder | A decoder for the instruction set of the Switch 2's GPU, and the format of its shader binaries and of the control section of compute programs. See [sass-decoder.md](sass-decoder.md) and [shader-format.md](shader-format.md). | `siicl vzip check-decoder` decodes every shader program in the sample and matches `nvdisasm` on every instruction. | Done |
| 4. Reference interpreter | Run compute programs on the CPU with exact results, as the reference that translations are checked against. See [interpreter.md](interpreter.md). | Tests run synthetic compute programs. | Done |
| 5. Compute translation | Translate compute programs to SPIR-V, run them on a Vulkan GPU, and compare the results with the interpreter. See [translation.md](translation.md) and [gpu-check.md](gpu-check.md). | `siicl vzip check-gpu` runs on the sample: the programs that both the translator and the interpreter cover match on every seed. The others stop at instructions that milestone 2 adds. | Done |

## Milestone 1: the first frame

### What "done" means

`siicl boot <dump.nup>` does all of the following with an unmodified game dump:

1. It loads the game's executables into one guest address space and starts the game's main thread, as the system's loader does.
2. It runs the game's AArch64 code, handles its supervisor calls (SVCs), and answers the requests the game sends to the system services it opens.
3. It writes a boot log outside the repository, to `~/.cache/siicl/<title id>/boot.log`. The log lists every thread the game starts, every SVC, every service the game opens, every service command with its result, and the text the game logs. When the game reaches something siicl does not implement, the log ends with that call, the guest address, the module and offset, and a backtrace.
4. It runs the GPU commands the game submits on a Vulkan GPU and shows the first image the game queues for display in a window. It also saves that image as a PNG file outside the repository.

The image must come from the game's own GPU commands. If the first image the game presents is only a cleared screen, a window showing that clear color meets the milestone. The first image with the game's draws and textures in it, such as a logo, is milestone 2.

### Out of scope for milestone 1

- Speed. Any speed counts.
- Sound. The audio services accept data and discard it.
- Input. siicl reports one connected controller with no buttons pressed.
- Network. The network services report no connection.
- Save data. The game starts with empty save data, kept outside the repository.
- Games other than the sample.

### Design decisions

- **CPU.** The game's code runs in Unicorn, the CPU emulator built on QEMU (Python package `unicorn`), with its `max` CPU model. A test on synthetic code ran every architecture feature in the scan report: LSE atomics, LDAPR, pointer authentication, dot product, half precision, CRC32 and AES. Unicorn is the first runtime dependency outside the standard library. Since then, `siicl boot` runs the code in siicl's fork of dynarmic by default, which is faster, and Unicorn is the fallback and the reference in tests ([cpu-backend.md](cpu-backend.md)).
- **Threads.** Guest threads run one at a time on one host thread. siicl switches threads at SVCs and after a fixed number of instructions. Runs are then repeatable, so boot logs from two runs can be compared.
- **Kernel and services.** siicl implements the kernel and the system services itself, in Python. It runs only the game's code, never the system's own modules.
- **Speed.** Not a goal for this milestone. Code that proves too slow can move to a compiled language afterwards, chosen by measuring real boots. [cpu-backend.md](cpu-backend.md) measures the Unicorn backend and plans the backend for real-time play.
- **Tests.** As elsewhere in the repository, tests build their own synthetic inputs: NSO files, AArch64 programs assembled with `aarch64-linux-gnu-as`, IPC messages and GPU command buffers.

### Stages

Progress on the sample: the boot runs to its 60 second limit of guest time without stopping on a missing service. siicl draws the game's frames on a Vulkan device: the loading screen, the title screen and, after a button press, the opening shot of the 3D scene. Some of the game's compute work doesn't run yet.

The game sets itself up through the applet, time, file system, account and network services, mounts its romfs, starts its engine, boots its graphics system through the graphics supervisor (whose commands siicl learned from the SDK's client code), opens the GPU driver service and the default display, initializes input (the mouse, the touch screen and the controllers), and starts NVN's device setup on the GPU driver: it opens the GPU device and an address space, maps and unmaps GPU memory, and creates and shows a display layer. It then opens its sockets (on the loopback only), the random number, SSL and add-on content services, and starts the chat library, which goes through the chat service and the graphics supervisor's chat session. The chat library's virtual camera service and the supervisor's image requirement (command 1510) follow, and the game sizes its window images.

The GPU driver then hands the window and its images to the window system's display plugin, which accepts them now that the requirement's alignment is one page (with a larger one it refused the window, and the game read through a null window). For each window image the window system then asks the supervisor for the image's size (command 435), creates a native memory object over the game's memory for it (111 and 423) and an image in that memory (429), and registers the image (315). The window setup then finishes, and the game's render thread acquires its first window image: the display session's command 212 tells it which of the layer's frame slots are free (while siicl answered that none was, the thread asked again once a second and nothing else ran).

NVN then creates its GPU channel: it opens a task scheduling group (`/dev/nvhost-tsg-gpu`) and a channel (`/dev/nvhost-gpu`), binds the channel to the address space and the group, allocates the channel's GPFIFO (which gives it a syncpoint) and its 3D engine object, and sets the channel's error notifier, timeout, preemption mode and zcull buffer. siicl answers the channel's GPFIFO submits and reads the pushbuffer words they point to, and the boot log names the classes and methods each submit uses: the host's methods, the 3D engine's and the compute engine's. siicl doesn't run them yet. After a dozen submits, the last of them a whole frame, the render thread presents its first image through the display session's command 229, a 1280 by 720 image in the frame slot it acquired, with the fence of its rendering. Two more frames follow, and the window's frame history reads the display's timestamps for each (command 53).

To choose its audio output the game then asks the audio device manager (`auddmg:u`) for its output devices, and siicl lists one, the speakers. The game then checks the speakers' stream format and profile with the device manager and opens its output stream through the audio system mixer service (`audsmx:u`), whose data event siicl keeps signalled so that the game can always write samples, which are discarded. The game then sets the output volume's automatic tuning mode on its audio device and attaches its stream to the speakers, and starts the stream.

The game then asks the chat service, many times, who is chatting (command 11), and siicl answers that nobody is. The camera library then starts up: it creates its context through the graphics supervisor (commands 601 and 602), which hands it a session to the camera service, opens the default client there and takes the camera connection event, which siicl never signals: no camera is connected. The game then asks the applet to begin using the camera resource (ICommonStateGetter command 650), which siicl answers with success. It then asks the camera service whether a camera is connected (command 29 of the camera user interface), and siicl answers with the error a console gives when none is, so the game takes its path for a console without a camera. siicl answers that with success, and the game closes its audio output stream and opens it again.

The game then checks for a connected controller: siicl's input service shows one, a full-key controller as player 1 with no button pressed, in the npad part of the input shared memory (with none, the game opened the controller-support applet, whose client aborted). The game then starts the controller's motion and mouse sensors and its vibration, and sends it vibration values. The game then opens the play report service (`prepo:u`) and saves a report, which siicl discards.

After that the boot no longer stops on a missing service: it runs to its 60 second limit of guest time, while the game presents about 30 frames a second (1409 by then) with a GPFIFO submit for each. siicl runs the submitted commands through its model of the GPU's engines. With `--gpu vulkan` it carries out their clears on a Vulkan device and saves presented frames as PNG files, and `--window` shows them in a window a few times a second, and it carries out draws on the device too, with the textures their programs sample.

While the sample loads, it draws no scene: each frame is a chain of full-screen passes over cleared targets, with an icon and a label drawn last. The load is CPU work on the game's job threads and takes about 14 seconds of guest time. After it the game draws twice as many passes per frame, one of them with more than a full-screen triangle. siicl carries out these draws too, including one a frame that samples a 3D texture of a single slice, which siicl now holds in a 3D image. The scene's colour target now holds what the game draws into it, and the tone-mapping pass after it samples 3D lookup textures.

Compute work fills them: before its first frame the game launches compute programs with QMDs loaded inline in the command stream, and it launches more of them each frame and at the end of the load. siicl now carries out these launches on the Vulkan device when it can translate the program, and writes what they store into the textures' guest memory, which fills two of the lookup textures. The full-screen passes themselves drew nothing until siicl gave the components of the position that a vertex program doesn't write the hardware's values (0, 0, 0, 1): their vertex program writes only x and y, and with w undefined the triangle was dropped.

The saved frames are no longer black. While the sample loads they show an icon and a label in a corner, and after the load a line of text that appears letter by letter in the middle of a black screen. The title screen follows about 21 seconds into the boot: two centred lines of text, then a start prompt with a pulsing button icon, which waits for a button. With A pressed through `--input`, the prompt fades out, a label types out in a corner, and the game starts drawing its 3D scene each frame (shadow maps, a scene target with depth, and a chain of bloom passes), but the saved frames show only the fading title text over a black background.

siicl now translates programs that sample 2D array textures (`TEX`, `TLD` and `TXD` with a layer index) and binds those textures as 2D array views, so none of the scene's draws is skipped any more and no compute program is left untranslated for reading one, yet the scene doesn't show. The scene was missing because the program launched each frame, which upscales the rendered image to the window image's source, uses tensor instructions the decoder doesn't know. Until siicl translates them, a stopgap carries out a compute program it can't translate whose only resources are one 2D texture it samples and one 2D image it stores, larger by one whole factor, as a filtered scaled copy. With it the 3D scene shows after the press: an opening shot with a caption typing out in a corner, which then fades to black. A coarse blocky pattern over parts of the shot went away once siicl laid out 2D colour textures in this GPU's GOB byte order, which swaps two bits of the older generation's order (3D textures keep the older one).

Not all of the compute work runs yet: a third launch samples textures, which siicl's compute launches don't bind yet, and a program writes a surface format siicl doesn't convert yet. See [boot.md](boot.md).

| Stage | Work | Done when | Status |
|---|---|---|---|
| 1. Loader | Place the modules (rtld first, then main, the subsdk modules and sdk) in a 39-bit address space, with the right permissions and zeroed BSS. Set up the main thread: stack, thread-local storage and entry registers. | Tests load synthetic NSO files. The sample runs its first instructions in rtld and stops at its first SVC. | Done |
| 2. Kernel | SVC dispatch. Memory: SetHeapSize, QueryMemory, MapMemory, SetMemoryPermission, SetMemoryAttribute, MapPhysicalMemory. Threads: create, start, exit, sleep, priority and core mask. Synchronization: ArbitrateLock, ArbitrateUnlock, WaitProcessWideKeyAtomic, SignalProcessWideKey, WaitForAddress, SignalToAddress, events and WaitSynchronization. GetInfo, GetSystemTick and the counter register. | Tests run a synthetic program for each SVC. The sample relocates itself and calls ConnectToNamedPort for the service manager. | Done |
| 3. IPC and services | Read and build IPC messages (CMIF and TIPC, domains, buffers and handles). A service base class that logs every command it does not know and returns an error that the log names. Services in the order the game opens them, starting with sm, set, appletOE, fsp-srv (the game's romfs, read from the NUP container, and empty save data), time, hid, apm, acc, pctl, nifm and lm. | Tests send synthetic messages. The sample finishes its system setup and opens the graphics services. | Done |
| 4. Graphics services | The Switch 2's graphics supervisor, which the SDK boots the graphics system through (`nn::gsv`, reached with the applet's GetGraphicsSupervisor; its commands are undocumented). nvdrv with the nvmap, nvhost-as-gpu, nvhost-gpu and nvhost-ctrl devices: GPU address spaces, channels and sync points. SVC 0x80, SetGpuMemoryAttribute. The display service and its binder interface: connect, request, dequeue and queue buffers. | The sample submits command buffers and queues its first image for display. The boot log lists the GPU methods it submitted. | Done |
| 5. GPU commands and the first frame | Read command buffers (GPFIFO entries and methods) and GPU virtual memory. The engines and methods the first frame uses: render targets, clears, copies, inline memory writes and the 3D engine's draw state. Translate the graphics shaders the first frame uses, building on the compute translation. Show the presented image in a window and save it as a PNG. | The window shows the first image the sample presents. | In progress |

### Risks

- The documentation the project relies on (switchbrew) covers the Switch 1 well, but Switch 2 changes such as new services, new SVCs and changed IPC commands are only partly documented. The boot log is how siicl finds them, and each one found is described in `docs/`.
- The Switch 2 boots its graphics system through a graphics supervisor whose commands no public documentation describes. siicl has to learn them from the SDK's client code in the sample, which takes longer than implementing a documented interface.
- The first frame may need graphics shaders with texture instructions, which the translator does not handle yet: 30 of the 48 compute programs in the sample stop at one. If so, stage 5 grows.
- The game may wait on threads, events or timing that one host thread does not reproduce. The scheduler stays simple at first and changes only when a boot log shows a hang.

## Milestone 2: the title screen

### What "done" means

`siicl boot <dump.nup>` shows the sample's title screen in a window, the first screen that waits for the player. On the way it shows the images before the title screen, starting with the first one that has the game's draws and textures in it, such as a logo. The game's own draws, shaders and textures make the image, and the window keeps showing the frames the game presents until the run ends. A comparison tool compares a frame that siicl saves with a frame of the same screen captured from the console, and reports where they differ. Milestone 2 doesn't require the two to match; the comparison starts the measurements that milestone 6 needs.

### Out of scope for milestone 2

- Speed, sound and input, as in milestone 1.

### Stages

| Stage | Work | Done when | Status |
|---|---|---|---|
| 1. Graphics shaders | Translate the vertex and fragment programs, and any other graphics stages the title screen uses, to SPIR-V with their inputs and outputs. Add the texture instructions (`TEX`, `TLD`, `TLD4`, `TXQ` and the others) to the translator and the interpreter, and the other instructions that stop the compute check now ([gpu-check.md](gpu-check.md)). | The GPU check covers graphics programs and texture instructions, and every program that the title screen uses matches the interpreter. | In progress |
| 2. Textures and surfaces | The texture and sampler descriptors the GPU reads, the GPU's memory layouts (pitch and block-linear), the formats of the game's textures and render targets, including the compressed ones, read and written in GPU memory. | Tests decode synthetic textures in each layout and format, and compare them with images the test builds. | In progress |
| 3. The 3D engine | The draw state: vertex and index buffers, constant buffers, blending, depth and stencil, the rasterizer, viewports and scissors. The draw commands (indexed, instanced and indirect), as Vulkan pipelines. The queries and sync points the game waits on. | Tests submit synthetic command buffers that draw known images. The title screen draws with no unimplemented method in the boot log. | In progress |
| 4. Presentation | Show each frame the game queues through the display service in the window, at the swap interval the game sets, at the output resolution of handheld mode. Save chosen frames as PNG files outside the repository. | The window shows the frames of a run, one after another. | In progress |
| 5. Frame comparison | A tool that aligns a frame that siicl saves with a frame captured from the console, and reports the differences by region. Both stay outside the repository. | The title screen is compared with a capture of it from the console, and the result is described in `docs/` in general terms. | Planned |

### Risks

- The title screen may need much more of the GPU than the first frame: more shader instructions, formats and engine methods. Each one found is added as a stage of work in this milestone.
- Public documentation of NVIDIA's command formats covers older GPUs than the Switch 2's. Methods that differ have to be learned from the SDK's code in the sample, as for the graphics supervisor in milestone 1.

## Milestone 3: in game

### What "done" means

An input script plays the sample from its title screen into its gameplay, to its first save, with sound. A second run starts from that save. Any speed counts: the repeatable mode plays the script the same way at any speed, so the two runs give the same boot log and the same frames each time.

### Out of scope for milestone 3

- Speed. A person can play with a host controller, but slowly.
- Docked mode. The game runs in handheld mode.

### Stages

| Stage | Work | Done when | Status |
|---|---|---|---|
| 1. Input | The shared memory of the input services: buttons, sticks, the mouse function of the controllers and the touch screen. A host controller, the mouse and the keyboard, read from Linux's input devices, behind an interface that the Windows build of milestone 4 stage 5 also implements. Input scripts: siicl records the input of each frame of a run, and plays a script back in the repeatable mode. | Tests play synthetic scripts. A script recorded from a person playing the sample plays back to the same frames. | In progress |
| 2. Save data | Save data that stays between runs, outside the repository, with the file system service's commit behaviour, and the user account it belongs to. | The sample saves, and a new run loads the save. | In progress |
| 3. Sound | The audio services the game uses, which accept data and discard it in milestone 1. Render the game's sound, decode the formats it uses, and play it through the host's sound server. Save the sound of a run as a file outside the repository. | Tests render synthetic sound commands and compare the samples with the expected ones. The sample plays its sound. | Planned |
| 4. Gameplay graphics | The shader instructions, formats and engine methods that gameplay uses beyond the title screen. | The script from the title screen to the first save draws with no unimplemented method in the boot log. | Planned |
| 5. Gameplay services | Each service command that the run from the title screen to the first save sends, found through the boot log. | The script runs to the first save with no unimplemented call. | Planned |

### Risks

- The sample's process descriptor doesn't list the Switch 1's audio renderer service, so its sound goes through other audio services, which siicl has to learn, likely from the SDK's code in the sample.
- Input scripts depend on the repeatable mode. If the game reads anything that differs between runs, such as the host's clock, the runs drift apart. The boot log comparison shows where.

## Milestone 4: real time

### What "done" means

On the reference host, running natively on Windows, siicl plays an input script through a route of the sample at the frame rate the console reaches on the same route, and a person can play the game with a host controller. siicl writes the time of each present, so the frame times of a run can be measured. Compiling shaders makes no frame late.

### Out of scope for milestone 4

- Matching the console's frame pacing exactly. That is milestone 6; milestone 4 measures it.

### Design decisions

- **CPU.** dynarmic, from siicl's fork, with one host thread for each guest core. See [cpu-backend.md](cpu-backend.md), whose stages 1 to 4 are stages 1 to 4 here. Unicorn is dropped with the Python runtime (stage 7): the native `siicl boot` runs on dynarmic only, and the instruction-by-instruction comparison of dynarmic with Unicorn goes with it. The tests of the dynarmic library stay.
- **Two modes.** The repeatable mode of the earlier milestones stays, for accuracy work and input scripts. A real-time mode uses the host clock, for play.
- **Platforms.** siicl runs as a native program on Linux and on Windows, never through Wine. The code that differs between them stays behind a few seams: the Vulkan loader, the window and its input, the native libraries (dynarmic and lz4), file locks and paths. New code makes no assumption that only holds on one of them.
- **Language.** siicl is rewritten in Rust as one native program, `siicl`, for everything that reads a dump: `info`, `scan`, `boot` and `vzip`. On Windows a boot of the sample is bound by siicl's Python code on one CPU core while the GPU is almost idle: a profile of the title screen puts about three quarters of the time in the GPU code (the macro engine, the draw state and the Vulkan backend) and about 2% in the kernel and the services. Rust runs as fast as C++, refuses data races in its own code when it compiles, checks the bounds of the game's data, and cargo builds it for Linux and Windows. dynarmic stays in C++ behind its C library. The compiler can't see what dynarmic's generated code and the GPU's threads do to guest memory through raw pointers, so stages 4 and 8 state who may write each part of it and when, and lock what is shared. No Python code loads the Rust code. The GPU's command path of stage 6 (GPFIFO, the macro engine and the engines) moves first, because a boot with `--gpu null` logs what it does. The kernel and the services follow (stage 7), checked against the Python boot's log byte for byte; then the Vulkan backend (the rest of stage 6), checked against the Python boot's frames; then the research tools (stage 10), checked against the output of the Python commands. The Python code is frozen at a tagged reference while the rewrite runs, and each Python module is removed once Rust tests check what its tests checked and no Python that remains (a command, `scripts/`, a test) imports it. Where the Python boot's log holds something that varies from run to run, such as a host path or an error text with a random folder name, the reference is fixed first so that two runs of it give the same log. Python stays only for the progress site, the roadmap chart and the pre-commit hook.

### Stages

| Stage | Work | Done when | Status |
|---|---|---|---|
| 1. A C library for dynarmic | Stage 1 of [cpu-backend.md](cpu-backend.md): dynarmic as a git submodule, and a C library that Python calls through `ctypes`. | Tests run synthetic programs on dynarmic from Python. | Done |
| 2. The missing instructions | Stage 2 of cpu-backend.md: the fork adds `LDAPR`, the pointer authentication forms, the LSE atomics and `CNTVCT_EL0`. | The instruction groups of the scan report give the same results on dynarmic as on Unicorn, except where Unicorn is wrong. | Done |
| 3. The backend for `siicl boot` | Stage 3 of cpu-backend.md: `siicl boot` runs the game on dynarmic, by default. | The sample boots on dynarmic to the same point as on Unicorn, 9.4 times faster inside the CPU. | Done |
| 4. Parallel cores and real time | Stage 4 of cpu-backend.md, in the Rust runtime of stage 7: one host thread for each guest core, with the shared exclusive monitor and a scheduler for each core, and the real-time mode beside the repeatable mode. | The sample runs with its threads on several host threads, and two runs in the repeatable mode still give the same boot log. | Planned |
| 5. Native Windows | siicl as a Windows program: the Vulkan loader (`vulkan-1.dll`), a Win32 window, input from the keyboard, the mouse and a host controller through the input interface of milestone 3 stage 1, the dynarmic and lz4 libraries built for Windows, and the tests and continuous integration on Windows as well as on Linux. | The tests pass on Windows and on Linux. Running natively on Windows, the sample boots to its title screen on the reference host's GPU, and an input script recorded there plays back to the same frames. | In progress |
| 6. The GPU in Rust | The shader translator, the GPU's command path (GPFIFO, the macro engine, the engines and the draw state) and the Vulkan backend in Rust, used by the native `siicl boot` of stage 7. The backend is first ported as it is, then changed: the game's surfaces stay on the host GPU between frames, and only what the game changed is copied; tiled surfaces are converted on the GPU; the draws of a submit share one command buffer; and the window presents through a swapchain, without reading frames back. | The SPIR-V of every program in the sample's archive that the Python translator handles is the Python translator's, byte for byte, and the programs it refuses, the Rust translator refuses for the same reason. The route to the main menu gives the same submit lines in the boot log and the same frames as the Python boot, in less time on the reference host. The Python GPU modules and their tests are removed, but for those that the Python research tools or `scripts/` still import, which go at stage 10. | In progress |
| 7. The runtime in Rust | The loaders, the address space, dynarmic linked into the program, the kernel, the SVCs, IPC, the services and `siicl boot` in Rust: one native program, which uses the crates of stage 6 directly. The Python runtime modules, Unicorn and their tests are removed once Rust tests, built on synthetic data as the Python tests are, check what those tests checked; the tests whose reference is Unicorn go with it. The Python research tools keep running until stage 10 replaces them, from an entry point that no longer imports the runtime modules. | `siicl boot` is a native program on Linux and on Windows, and in the repeatable mode, with `--gpu null` and `--gpu off`, its boot log of each dump is the Python boot's on dynarmic (`--cpu dynarmic`) byte for byte, times included. | In progress |
| 8. GPU speed | Process GPU commands on host threads of their own. Compile every shader program in the game's archive before play, using the Vulkan features that keep shaders apart from the draw state, and keep the result between runs. | A run of the route compiles no shader during play, and the GPU commands of a frame take less time than a frame lasts. | Planned |
| 9. Frame times | Present frames at the display's refresh, with the game's swap interval. Write the time of each present, and a tool that reports the frame times of a run and of a capture from the console. | The frame times of a route are reported for siicl and for the console, and siicl reaches the console's frame rate. | Planned |
| 10. The tools in Rust | `info`, `scan`, the `vzip` commands, the shader interpreter and the GPU check in the native `siicl`. The Python package keeps only the progress site, the roadmap chart and the pre-commit hook, and needs no package from PyPI. | Each command prints, and writes to its output folder, what the Python command did, byte for byte, on the dumps, but for the wall-clock times it reports. A command whose output depends on which worker process finishes first, as `vzip verify` does, is compared with one worker. And `git ls-files '*.py'` lists only the site, the roadmap chart, the hook and their tests. | In progress |

### Risks

- Compiling every shader program of the archive may take minutes on the first start. Stage 8 measures it.
- The rewrite freezes the Python runtime: new work on milestones 2 and 3 waits, or lands in Rust once the part it touches has moved. A difference in the order of wake-ups, timers or handles changes every boot log line after it, so the Rust kernel keeps Python's orders exactly and is compared with the Python boot from its first stage on. Between the end of stage 7 and the Vulkan port of stage 6, `siicl boot` on `main` draws no frames and opens no window; the reference tag still does, for anyone who needs them meanwhile.
- The game writes GPU data from its CPU threads. Finding those writes without copying all GPU memory each frame needs page protection or the GPU driver's sync points, and either can cost more than a frame allows.

## Milestone 5: the whole game

### What "done" means

A person plays the sample from the start of the game to its end, in real time, in handheld and docked mode. Over the whole game, every service command it sends is implemented, so the boot log has no unimplemented call. A session of four hours runs without a crash and without growing memory use. The playthrough is recorded as input scripts, one for each part of the game, which become the routes of milestone 6.

### Stages

| Stage | Work | Done when | Status |
|---|---|---|---|
| 1. Operation modes | Handheld and docked mode, and changing between them while the game runs: the output resolution, the performance mode the game is told about, and the notifications it receives. | The sample changes mode in a run and keeps running in both. | Planned |
| 2. System features used offline | The system applets and services the game calls without a network: for example the software keyboard, the error and controller applets, the shared fonts, add-on content the owner has dumped, and screenshots, which go to a folder outside the repository. | Each one the game calls during the playthrough works. | Planned |
| 3. Video | Videos the game plays, through the system's video decoder services if it uses them. | Every video of the playthrough plays with its sound. | Planned |
| 4. Long sessions | Sleep and wake, the home menu taking focus and giving it back, and memory use over hours. | A four-hour session, with sleep and focus changes, ends without a crash and with the memory use it had after the first hour. | Planned |
| 5. The playthrough | Play the game from its start to its end, and fix what each part of it needs. Record each part as an input script. | The game is complete, and each part's input script plays back. | Planned |

### Risks

- The amount of work depends on how many system features the game uses, which only the playthrough shows in full.

## Milestone 6: parity with the console

### What "done" means

On every route recorded in milestone 5, each measure in [Parity with the console](#parity-with-the-console) is within its limit, both with siicl running natively on Windows on the reference host and with siicl running natively on Linux on a host with a GPU.

### Stages

| Stage | Work | Done when | Status |
|---|---|---|---|
| 1. Reference recordings | A capture device for the console's video and audio output, and a device that plays an input script on the console as a controller. Record each route twice on the console, and store the recordings outside the repository. | Every route has two recordings from the console, and the differences between them set the limits. | Planned |
| 2. Comparison tools | Compare a run of siicl with the recordings of its route: images, frame times, sound and response to input. Build on the frame comparison of milestone 2 and the frame times of milestone 4. | A run of each route produces a report of every measure against its limit. | Planned |
| 3. GPU accuracy | Shader arithmetic as the console's GPU computes it, including fused multiply-add, rounding, subnormal numbers, NaNs and the approximations of `MUFU`. Texture filtering and sampling, format conversions, blending, and any upscaling the game uses. | The images of every route are within the limit. | Planned |
| 4. Timing | The timing the game sees: GPU times and queries, the system clock, and how the kernel schedules threads on cores, as on the console, so the game makes the same choices, such as its dynamic resolution. Frame pacing and response to input as on the console. | The frame times and the response to input on every route are within the limits. | Planned |
| 5. Sound accuracy | Mixing, resampling and effects as the console computes them. | The sound of every route is within the limit. | Planned |
| 6. CPU accuracy | The instructions still missing from dynarmic (half-precision arithmetic, the performance monitor registers and memory tagging), floating point as the console's CPU computes it, and whatever the game logic comparison shows. | An input script played on siicl and on the console reaches the same states on every route. | Planned |

### Risks

- A faster host GPU makes a game with dynamic resolution choose higher resolutions than on the console. Parity then needs siicl to report the console's GPU times to the game, not the host's. Stage 4 decides how.
- If the game uses an upscaler that runs a neural network on the console's GPU, its output depends on that network. Parity then needs the same network on the host, or images that the comparison can't tell apart from its output.
- Some differences can't be seen from outside the console. The measures cover what the recordings show: images, sound, frame times and response to input.
