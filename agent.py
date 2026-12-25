"""The finished agent, used for deployment. During the workshop, run the files in steps/."""

from importlib import import_module

from livekit import agents

# import_module, because a plain import can't have a hyphen in the name.
server = import_module("steps.step7-handoff").server

if __name__ == "__main__":
    agents.cli.run_app(server)
