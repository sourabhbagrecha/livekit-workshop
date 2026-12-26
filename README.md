# Voice agent workshop

Build one voice agent in eight steps, with LiveKit Agents 1.9, Gemma 4 31B, and Gemini 3.8 Flash TTS.
All models run through LiveKit Inference, so you need no Google key.

## Do this before the workshop (about 10 minutes)

1. Create a free account at https://cloud.livekit.io.
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and the LiveKit CLI:
   - macOS: `brew install livekit-cli`
   - Linux: `curl -sSL https://get.livekit.io/cli | bash`
   - Windows: `winget install LiveKit.LiveKitCLI`

   <details>
   <summary><b>Install uv if you don't have it already</b></summary>

   Run `uv --version`. If it prints a version, you can skip this.

   macOS and Linux:

   ```shell
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Windows (PowerShell):

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   With Homebrew: `brew install uv`

   Then open a new terminal and run `uv --version` to check that it works.

   </details>

3. Clone this repo and go into its folder:

   ```shell
   git clone https://github.com/sourabhbagrecha/livekit-workshop.git
   cd livekit-workshop
   ```

4. In that folder, run:

   ```shell
   lk cloud auth        # sign in and link your project
   lk app env -w        # write your keys to .env.local
   uv sync              # install packages
   uv run python -m livekit.agents download-files
   ```

5. Check that it works: run `lk agent dev steps/step1-basic.py`, open the Agent Console link it prints, click
   **Start a session**, and say hello.

## During the workshop

Each step is a complete agent. Run it from this folder:

```shell
lk agent dev steps/step2-turn-taking.py
```

Open the Agent Console link it prints and start a session. If you edit the file, the agent reloads
by itself. To move to the next step, press Ctrl+C, run the next file, and open the new link.

| Step | File | Adds |
| --- | --- | --- |
| 1 | `step1-basic.py` | The smallest agent: speech to text, LLM, text to speech |
| 2 | `step2-turn-taking.py` | Turn detection and voice isolation |
| 3 | `step3-personality.py` | Personality, a Gemini voice, expressive speech |
| 4 | `step4-fallbacks.py` | Fallback models |
| 5 | `step5-metrics.py` | Latency per turn and usage per session |
| 6 | `step6-tools.py` | A weather tool and the LiveKit docs MCP server |
| 7 | `step7-handoff.py` | A consent task and a handoff to a second agent |
| 8 | `step8-guardrails.py` | A decision model that blocks prompt leaks, malicious prompts, and off-topic questions. Builds on step 6 |

Fell behind? Run the current step and carry on.

## Deploy the final agent

`agent.py` runs step 7, so there is nothing to copy.

```shell
lk agent create --region ap-south    # or us-east, eu-central
```

## Limits on the free plan

- $2.50 of model credits a month, shared across all your free projects.
- 5 connections at a time for each speech model. Use your own project, not a shared one.
- Step 7 saves `transcript.json` only if you say yes. Cloud recording is off in that step.
