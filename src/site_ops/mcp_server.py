"""Mock MCP server over the synthetic site, an MCP layer over a building snapshot.

Run: TOOLSET=raw|compact python -m site_ops.mcp_server   (stdio transport)
"""

import os

from mcp.server.fastmcp import FastMCP

from site_ops.toolsets import TOOLSETS


def build_server(toolset: str) -> FastMCP:
    if toolset not in TOOLSETS:
        raise ValueError(f"Unknown toolset '{toolset}'. Choose from {list(TOOLSETS)}.")
    server = FastMCP(f"site-ops-{toolset}")
    for fn in TOOLSETS[toolset]:
        server.tool()(fn)
    return server


def main() -> None:
    build_server(os.environ.get("TOOLSET", "compact")).run()


if __name__ == "__main__":
    main()
