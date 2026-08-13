# CVEEP Vaccine Media Monitoring Agent

This repository contains a U.S. vaccine media-monitoring agent built with Google's Agent Development Kit (ADK) and Bright Data's Model Context Protocol (MCP). It runs a daily news/web sweep, verifies required outlets and publication dates, and produces a paste-ready CVEEP email draft.

## Prerequisites

- Python 3.12 or later
- Node.js and npm (for Bright Data MCP)
- Google Gemini API key
- Bright Data account with active Web Unblocker API zone (For Browser capabilities, Scraping Browser zone is required as well)

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/MeirKaD/MCP_ADK.git
cd MCP_ADK
```

### 2. Create and activate a virtual environment

```bash
# For macOS/Linux
python -m venv .venv
source .venv/bin/activate

# For Windows
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install the required packages

```bash
pip install 'google-adk[mcp]' google-generativeai python-dotenv
```

### 4. Install Bright Data MCP package

```bash
npm install -g @brightdata/mcp
```

### 5. Set up environment variables

Create a `.env` file in the root directory by copying the `.env.template`:

```bash
cp .env.template .env
```

Then, edit the `.env` file and add your Google Gemini API key and Bright Data API token:

```
GOOGLE_GENAI_USE_VERTEXAI="False"
GOOGLE_API_KEY="YOUR_GEMINI_API_KEY"
BRIGHT_DATA_API_TOKEN="YOUR_BRIGHT_DATA_API_TOKEN"
```

### 6. Configure optional Bright Data zones

The API token is read from `.env`; do not hardcode it in `agent.py`. If you use custom Bright Data zones, add them to `.env`:

```
BRIGHTDATA_WEB_UNLOCKER_ZONE="YOUR_WEB_UNLOCKER_ZONE"
BRIGHTDATA_BROWSER_ZONE="YOUR_BROWSER_ZONE"
```

## Running the Agent with ADK Web Interface

### 1. Start the ADK Web Server

```bash
adk web
```

This will start a local web server, typically at `http://localhost:8000`.

### 2. Access the Web Interface

Open your browser and navigate to `http://localhost:8000` to interact with your agent through the ADK web interface.

## How the Agent Works

The sequential workflow uses three specialized stages:

1. The planner calculates the scan window in Eastern Time. It searches the most recent hour first, then expands through the prior 24 hours except on Mondays, when the full window starts at 11:00 a.m. ET on the previous Friday.
2. The researcher runs date-filtered discovery and the vaccine keyword sweep, checks the required national and regional outlets, and validates each original publication date before a story becomes eligible. A clearly stated calendar date is sufficient; a specific time and timezone are not required.
3. The publisher selects stories by importance and recency and formats only the finished CVEEP email.

A Python-level publisher gate rejects stale dates, report-style sections, ASCII diagrams, bare or unverified URLs, and malformed story lines. If formatting fails but verified research stories exist, the gate reconstructs a clean email from those verified entries instead of erasing the story list. It uses the no-results email only when no safe story can be recovered.

The agent uses Gemini 3.5 Flash with automatic exponential-backoff retries for temporary 408, 429, and 5xx responses. It uses Bright Data's Model Context Protocol (MCP) to perform searches and retrieve article content. Set `CVEEP_MODEL` in `.env` only if you intentionally want to override the tested default.

The agent initializes the MCP toolset asynchronously when the first request is received, connecting to Bright Data's services to enable web search capabilities.

## Features

- Daily U.S. vaccine news and web search using Bright Data MCP
- Most-recent-hour-first search strategy
- Exact 24-hour and Monday scan-window handling in Eastern Time
- Code-level rejection of missing, ambiguous, or out-of-window publication dates
- Required national, policy, trade/science, and regional outlet checks
- Retention and labeling of relevant paywalled or inaccessible results
- Verified URLs and anti-fabrication rules
- Fail-closed final-output validation
- Paste-ready CVEEP email formatting

Eligible subscription-only stories are marked `[PAYWALL]` immediately after the linked headline. Other access failures are marked `[FULL TEXT UNAVAILABLE]`.
- Automatic cleanup of resources when the agent terminates

## Customization

You can customize the agent's behavior by modifying the `web_search_agent/agent.py` file:

- Change the model by updating the `model` parameter
- Modify the agent's description and instructions
- Add additional tools or capabilities

## Troubleshooting

If you encounter issues:

1. Ensure your Google Gemini API key is valid
2. Check your Bright Data credentials
3. Verify that Node.js and npm are correctly installed
4. Make sure you have the correct version of Python and all required packages

## License

MIT

## Acknowledgements

- Google Agent Development Kit (ADK)
- Bright Data MCP
