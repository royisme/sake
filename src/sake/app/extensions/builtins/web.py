"""Built-in extension: web search and page reading."""

from sake import config
from sake.agent.tools.extensions import read_url_definition, web_search_definition
from sake.app.extensions.models import ExtensionAPI


def setup(api: ExtensionAPI) -> None:
    """Register the web tools unless ``web_tools`` is off."""
    if config.effective_prefs(api.context.workspace).web_tools is False:
        return
    api.register_tool(web_search_definition())
    api.register_tool(read_url_definition())
