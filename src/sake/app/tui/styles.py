"""Application CSS for the TUI shell."""

from __future__ import annotations

APP_CSS = """
#session-bar {
    height: 1;
    background: $panel;
    padding: 0 2;
}

#transcript {
    height: 1fr;
    padding: 1 3 0 2;
    background: $background;
}

#body {
    height: 1fr;
    layers: base overlay;
}

#main-col {
    width: 1fr;
    height: 1fr;
    layer: base;
    layers: base overlay;
    align: center bottom;
}

#sidebar {
    width: auto;
    min-width: 0;
    height: 1fr;
    layer: base;
    border-left: solid $border;
}

#sidebar.-overlay {
    layer: overlay;
    dock: right;
}

#sidebar-header {
    height: 1;
    padding: 0 1;
}

#sidebar-title {
    width: 1fr;
    height: 1;
    color: $foreground;
    text-style: bold;
}

#sidebar-collapse {
    width: 3;
    height: 1;
    min-width: 3;
    padding: 0;
    border: none;
    background: transparent;
}

#sidebar-add {
    width: 3;
    height: 1;
    min-width: 3;
    padding: 0;
    border: none;
    background: transparent;
}

#sidebar-add:hover, #sidebar-collapse:hover {
    background: $surface;
}

#sidebar-tabbar {
    height: 1;
    padding: 0 1;
    scrollbar-size-horizontal: 0;
}

.sidebar-tab {
    width: auto;
    height: 1;
}

.tab-button {
    width: auto;
    height: 1;
    min-width: 3;
    padding: 0 1;
    border: none;
    background: transparent;
    color: $text-muted;
}

.tab-button.-active {
    background: $surface;
    color: $foreground;
    text-style: bold;
}

.tab-close {
    width: 4;
    height: 1;
    min-width: 4;
    padding: 0;
    border: none;
    background: transparent;
    color: $text-muted;
}

.tab-close:hover, .tab-button:hover {
    background: $surface;
}

#sidebar-search-input {
    height: 1;
    border: none;
    padding: 0 1;
}

#sidebar-scroll {
    height: 1fr;
}

#sidebar-overview, #sidebar-detail, #sidebar-task-rows, #sidebar-groups {
    height: auto;
}

#sidebar-detail {
    display: none;
}

#sidebar-hints {
    height: 1;
    padding: 0 1;
    color: $text-muted;
}

#task-count {
    height: auto;
    padding: 0 1;
    color: $text-muted;
}

#sidebar-empty {
    height: auto;
    padding: 1;
    color: $text-muted;
}

#sidebar-detail-text {
    height: auto;
    padding: 1;
}

#sidebar-preview-host, #sidebar-preview-pane {
    height: auto;
}

#sidebar-preview-hscroll {
    height: auto;
}

#sidebar-preview-hscroll #sidebar-preview-text {
    width: auto;
    height: auto;
}

MessageView {
    margin-bottom: 1;
}

MessageView.user {
    background: $surface;
    border-left: thick $secondary;
    color: $foreground;
    padding: 0 2;
    margin: 0 0 1 2;
}

MessageView.system {
    color: $text-muted;
    border-left: tall $border;
    padding: 0 1;
    margin: 0 0 1 2;
}

AssistantMessageView {
    margin: 1 0 1 2;
    padding: 0;
}

AssistantMessageView MarkdownParagraph {
    max-width: 100;
    text-align: left;
}

AssistantMessageView MarkdownH1, AssistantMessageView MarkdownH2,
AssistantMessageView MarkdownH3, AssistantMessageView MarkdownH4,
AssistantMessageView MarkdownH5, AssistantMessageView MarkdownH6 {
    max-width: 100;
    text-align: left;
}

AssistantMessageView MarkdownH1 {
    content-align: left middle;
    text-style: bold;
}

AssistantMessageView MarkdownBlockQuote {
    max-width: 100;
    text-align: left;
    background: $surface;
    border-left: outer $border;
}

AssistantMessageView MarkdownBulletList, AssistantMessageView MarkdownOrderedList {
    max-width: 100;
    text-align: left;
}

AssistantMessageView MarkdownBlock:dark > .code_inline {
    background: $surface;
    color: $foreground;
}

AssistantMessageView MarkdownBlock:light > .code_inline {
    background: $surface;
    color: $foreground;
}

AssistantMessageView MarkdownTable {
    width: 1fr;
    max-width: 100%;
    background: transparent;
}

AssistantMessageView MarkdownTable:light {
    background: transparent;
}

.role-tag {
    text-style: bold;
    margin-top: 1;
    padding: 0 1;
}
.role-tag.role-user {
    color: $foreground;
}
.role-tag.role-assistant {
    color: $secondary;
}
.role-tag.role-system {
    color: $text-muted;
}
#transcript > .role-tag:first-child {
    margin-top: 0;
}

TurnDivider, TurnHeader {
    height: auto;
    padding: 0 1;
}

ThinkingBlock {
    height: auto;
    padding: 0 1;
    margin-left: 2;
}

ThinkingBlock:focus {
    background: $surface;
}

ActivityGroupView {
    height: auto;
    padding: 0 1;
    margin: 0 0 0 2;
}

ActivityGroupView:focus {
    background: $surface;
}

#context-warn {
    display: none;
    height: auto;
    padding: 0 1;
    margin: 0 2 0 2;
    background: $warning 15%;
}

#dock {
    height: auto;
    max-height: 100%;
}

#turn-status {
    height: 1;
    padding: 0 2;
}

#welcome {
    border: none;
    background: transparent;
    width: 100%;
    height: 1fr;
    content-align: center middle;
    text-align: left;
    padding: 1;
}

#attachment-bar {
    height: auto;
    margin: 0 1;
    padding: 0 1;
    display: none;
    align: left middle;
}

.attachment-chip {
    width: auto;
    height: 1;
    padding: 0 1;
    margin-right: 1;
    background: $panel;
    color: $text;
}

.attachment-chip:hover {
    background: $accent;
    color: $text;
}

.attachment-hint {
    width: auto;
    height: 1;
    color: $text-muted;
}

#input-bar, #input-bar.-busy:focus-within {
    height: auto;
    border-top: solid $border;
    border-bottom: solid $border;
    background: transparent;
    margin: 0;
    padding: 0;
    align: left top;
}

#input-bar:focus-within {
    border-top: solid $scrollbar;
    border-bottom: solid $scrollbar;
}

#input-bar.-shell, #input-bar.-shell:focus-within {
    border-top: solid $warning;
    border-bottom: solid $warning;
}

#input-bar.-recording, #input-bar.-recording:focus-within {
    border-top: solid $error;
    border-bottom: solid $error;
}

#input-bar.-voice-busy, #input-bar.-voice-busy:focus-within {
    border-top: solid $secondary;
    border-bottom: solid $secondary;
}

#prompt-caret {
    width: 2;
    color: $text-muted;
    text-style: bold;
}

#input-bar:focus-within #prompt-caret {
    color: $secondary;
}

#input-bar.-shell #prompt-caret {
    color: $warning;
}

#input-bar.-recording #prompt-caret {
    color: $error;
}

.shell-command {
    height: auto;
    margin: 0 0 0 2;
    padding: 0 2;
    background: $surface;
    border-left: thick $warning;
    color: $foreground;
}

.shell-output {
    height: auto;
    margin: 0 0 1 2;
    padding: 0 2;
    border-left: thick $border;
    color: $text-muted;
}

ToastRack {
    dock: top;
    align: right top;
    margin-top: 1;
    margin-bottom: 0;
}

#prompt-input {
    border: none;
    background: transparent;
    height: 1;
    padding: 0;
    width: 1fr;
}

#prompt-input:focus {
    border: none;
    background: transparent;
}

#goal-bar {
    height: auto;
    color: $text-muted;
    padding: 0 1;
    display: none;
}

#task-tree {
    display: none;
    height: auto;
    color: $text-muted;
    padding: 1;
}

#run-summary {
    height: auto;
    color: $text-muted;
    padding: 1;
    display: none;
}

#footer {
    height: 1;
    padding: 0 2;
}

#key-hints {
    width: 1fr;
    height: 1;
    padding: 0;
    color: $text-muted;
}

#status-line {
    width: auto;
    height: 1;
    background: transparent;
    color: $text-muted;
    padding: 0;
}

Screen.-narrow #session-bar {
    padding: 0 1;
}

Screen.-narrow #transcript {
    padding: 0 1;
}

Screen.-narrow #welcome {
    padding: 0;
}

Screen.-narrow #attachment-bar {
    margin: 0;
    padding: 0 1;
}

Screen.-narrow #footer {
    padding: 0 1;
}

Screen.-narrow #context-warn {
    margin: 0 1;
}

"""

__all__ = ["APP_CSS"]
