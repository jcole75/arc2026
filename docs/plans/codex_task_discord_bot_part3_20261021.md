# Codex task (2026-10-21, part 3): the token is now VISIBLE in Brave — copy it to the file, then enable the intent for Jack's Claude Code session

You are working on Jack Cole's machine with his explicit authorization (bypass permissions). Goal: do the four Discord
developer-portal steps below with browser/computer automation, so that Jack's coordinator session can run its bot.
Jack is logged in to Discord in **Brave** (his desktop browser; your earlier attempt found Chrome unreachable and
computer-use exposing Brave only). Use Brave through your computer-use tool: open a new tab in the running Brave window,
navigate it, click/type as a person would. Do not create any Discord account and do not sign in with any password. If a login page appears, stop and write that in the report.

## Steps (Discord developer portal: https://discord.com/developers/applications)
1. The application **Lattice** already exists (Jack cleared the captcha). Open it from the applications list. If it is
   NOT there, stop and say so in the report — do not create another one and never interact with a captcha.
2. Jack has just completed the password/MFA step in the open Brave tab (Bot tab of the Lattice app), so the new token
   is displayed on the page right now. DO NOT click Reset Token again (that re-triggers MFA). Use the page's **Copy**
   button next to the token and write the clipboard to the file
   `/home/jcole75/.arc2-discord/token` (one line, no trailing text), then `chmod 600` it. **Never print the token,
   never put it in the report, logs, chat, git, or any other file.** On the same page, under *Privileged Gateway
   Intents*, turn ON **Message Content Intent** (and Server Members Intent is fine to leave off). Save changes.
3. Open **OAuth2 → URL Generator**. Tick scope **bot**. Tick bot permissions: View Channels, Send Messages,
   Send Messages in Threads, Read Message History, Embed Links, Attach Files, Add Reactions. Copy the generated URL.
4. Also note the application's **Application ID** (General Information page).

## Report
Write `/home/jcole75/arc2026/docs/plans/codex_task_discord_bot_20261021_report.md` with: the OAuth invite URL, the
Application ID, confirmation that Message Content Intent is on, and whether the token file exists (`ls -l` output
only — never its contents). Keep it short.

## Tools
Use the `unified-computer-use` plugin on the **Brave** window (screenshots + clicks + typing). Do not try to attach to
Chrome or to launch Playwright; both failed in the previous run (see docs/plans/codex_task_discord_bot_20261021_report.md).
For the token: after Reset Token, use the page's copy button, then write the clipboard to the file with a shell
command such as `xclip -o -selection clipboard > /home/jcole75/.arc2-discord/token` (or `wl-paste`), and verify with
`wc -c` only — never `cat` it. Install nothing system-wide; a `pip install playwright` inside `/home/jcole75/.arc2-discord/venv`
is fine. Do not touch any other site, account or setting. If something cannot be completed, stop and say exactly
which step and why in the report.
