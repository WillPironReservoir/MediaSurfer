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

The optimized workflow uses one bounded research agent plus deterministic Python validation:

1. Python calculates the Eastern Time scan dates and injects them into the research instructions without a separate model call.
2. Gemini runs the keyword and required-outlet sweep in bounded batch searches and scrapes, then returns only compact story records. Large scrape payloads are reduced to the title, opening text, publication-date evidence, and access indicators before they re-enter the model context.
3. Python verifies that every URL appeared in a live tool result, rejects stale or ambiguous dates, deduplicates URLs, applies access labels, and constructs the final email without a publisher model call.

Each scan excludes prior conversation history from Gemini context, uses low thinking, and caps model output. These controls reduce runtime and token use while preserving the outlet sweep and source-validation rules.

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
- Deterministic final-output validation and formatting
- Paste-ready CVEEP email formatting
- Bounded, compact tool payloads and no redundant planner/publisher model calls
- Automatic cleanup of resources when the agent terminates

Eligible subscription-only stories are marked `[PAYWALL]` immediately after the linked headline. Other access failures are marked `[FULL TEXT UNAVAILABLE]`.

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
