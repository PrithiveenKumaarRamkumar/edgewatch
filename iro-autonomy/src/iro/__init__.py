"""IRO autonomy: the body service, reflexes and agent bridge for the IRO companion robot.

See README.md for the process map. In one line: edgewatch sees, the body service owns the boards
and runs the fast reflexes, ZeroClaw (a local model) makes the slow decisions through MCP tools,
and a teleop operator always wins.
"""

__version__ = "0.1.0"
