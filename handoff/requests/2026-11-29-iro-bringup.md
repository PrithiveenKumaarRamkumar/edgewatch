# The user's request to bring IRO up (2026-11-29), word for word

The user sent this on the third laptop, the day after the 2026-11-27 handoff (`ebaef18`). It answers next steps A-D
in `handoff/README.md`, "As of 2026-11-27". It is quoted exactly as typed:

> You have approval for executing step A through D and we will be tethering with IRO tomorrow till then we will be resuming work in this laptop and don't worry about the temporary windows profile, I will make sure the system doesn't sign out by plugging it into charger and not shutting down.
> yes do not touch exisisting setup, create a new virtual environment and point at ~/pi_prithiveen for the installer.
> OK for opening the camera (step C)
> Try to connect with the second laptop's SSH key or else create one and tether to IRO using raspberry pi connect.
> Git is allowed to be setup in IRO. Proceed to install laya
> I am working on incorporating a cooler system for IRO but till then it is going to be only short demo runs.
> Tomorrow after connecting with IRO proceed with implementation and just stop to tell me before running edgewatch on IRO's camera. Go as per recommendation and don't make any interrupt stops in between for my approval just document all your changes and decisions and why you made the choices among alternatives with the chosen path mentioned with (recommended).
> Tests on the robot: Run edgewatch and show me how it runs from IRO's camera have a local stream with a camera dashboard showing emotion analytics and prediction just like how we earlier experimented running in local-cpu-emotion-fer where laptop camera was accessed but instead I want it launching with IRO's camera.
>
> Before you make implementational changes on IRO'S ~/pi make sure there is a backup copy of the pi code just like pi2 in the repository.
> Ok for step D

## How Claude read it

The decisions that follow from it are in `docs/superpowers/specs/2026-11-29-iro-bringup-design.md`.

**Approved:**
- **Steps A-D:**
  - A, this laptop's setup, was already done on 2026-11-27.
  - B, the installer under the IRO rules.
  - C, reading IRO's camera settings, which opens the camera.
  - D, the acceptance run, kept short.
- **Git on IRO,** and installing Laya there.

**Changed from the earlier rules:**
- "No git on IRO" no longer holds: git may be set up on IRO.
- Commits still happen on the laptop.

**Unchanged:**
- **The existing setup stays untouched:** `~/pi`, `~/pi2`, `~/robot-venv`, `~/esptool-venv`, the firmware and the services.
- **The installer** gets a new venv and points at `~/pi_prithiveen`.

**The one stop:** before edgewatch runs on IRO's camera, Claude stops and tells the user.

**Not approved, so kept off:**
- IRO's microphones (speech and sound direction stay off);
- the ESP32 firmware;
- long runs: no run longer than a short demo until the cooler is fitted.

**The backup:** "IRO's ~/pi" is read as the robot's pi code. `~/pi` itself stays untouched, as the user's second line
says. Before any change on IRO, the repo gets `iro-robot/pi/`, an untouched copy of `~/pi` beside `iro-robot/pi2/`.
