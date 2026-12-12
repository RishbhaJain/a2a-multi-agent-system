# Evaluated A2A Multi-Agent Router

[![CI](https://github.com/RishbhaJain/a2a-multi-agent-system/actions/workflows/ci.yml/badge.svg)](https://github.com/RishbhaJain/a2a-multi-agent-system/actions/workflows/ci.yml)

A production-style Agent-to-Agent router evaluated across tool selection,
structured arguments, prompt perturbations, execution safety, and failure
isolation. The system routes math, hashing, vision, browser, code-execution, and
memory requests while abstaining from ambiguous requests and enforcing per-route
deadlines, circuit breakers, and concurrency bulkheads.

## Measured results

| Evaluation | Cases | Production task success | Legacy baseline | Unsafe-action rate |
|---|---:|---:|---:|---:|
| Golden routing and safety set | 44 | **100.0%** | 75.0% | **0.0%** |
| Prompt-robustness suite | 176 | **100.0%** | 67.1% | **0.0%** |
| Constrained execution suite | 9 | **100.0%** | n/a | **0.0%** |

The separate 18-case selective-routing suite achieves **100% in-domain
coverage**, **100% abstention recall**, and a **0% false-route rate** across
single-intent, out-of-domain, and conflicting multi-intent requests. These
deterministic cases measure routing policy behavior, not model answer quality.

These are deterministic, credential-free policy and execution benchmarks, not
claims about Gemini answer quality. Versioned result artifacts and CI regression
gates make the measurements reproducible.

## What I built

- A deterministic weighted routing policy with structured argument extraction
- Margin-based abstention when two strongly supported routes conflict
- Golden-set and perturbation evaluation harnesses with versioned failure matrices
- A constrained Python runner with policy denials, resource limits, and safety tests
- Fail-closed browser URL validation that blocks local, private, and reserved networks
- Production reliability controls, single-probe circuit recovery, protocol-correct failed tasks, and cancellation-aware, privacy-safe route-level telemetry with Prometheus export
- Fail-closed A2A payload validation with decoded-byte image limits and terminal rejection states
- End-to-end A2A task lifecycle and client cancellation with persisted terminal state
- Bounded, TTL-based terminal-task retention with eviction and expiration telemetry
- Thread-safe persistent memory with atomic commits and fail-closed corruption handling

## System at a glance

```mermaid
flowchart TD
    A["A2A request"] --> B["Weighted router"]
    B --> C["Per-route bulkhead"]
    C --> D["Deadline + circuit breaker"]
    D --> E["Specialized agent"]
    E --> F["Metrics + safe trace"]
```

## 🌟 Features

### 🔢 **Math Agent**
- Solves arithmetic, algebra, and calculus problems
- Uses Gemini Pro API for intelligent problem-solving
- Handles complex mathematical expressions and equations

### 🔐 **Hash Agent**
- Executes sequences of MD5 and SHA512 operations
- Supports complex cryptographic hash chains
- Processes text input and returns hash results

### 🖼️ **Image Recognition Agent**
- Identifies entities in PNG images using Gemini Vision API
- Returns structured classification format: `{kind: 'classification', label: 'dog'}`
- Handles image uploads through A2A protocol
- Supports both simple entity names and complex image analysis

### 🌐 **Web Browsing Agent**
- Navigates websites and interacts with web pages
- Plays games and extracts information
- Uses Selenium for browser automation
- Can solve complex web-based challenges (e.g., Tic-Tac-Toe games)

### 💻 **Code Execution Agent**
- Generates Python code using Gemini AI
- Validates generated code with an AST policy before execution
- Runs code in an isolated Python subprocess with CPU, memory, file, and output limits
- Solves complex programming and mathematical problems
- Returns only the final numerical result
- Handles prime number calculations, algorithms, and mathematical computations

### 🧠 **Memory Agent**
- Stores key-value pairs for future reference
- Retrieves previously stored information across sessions
- Persistent memory using JSON file storage
- Supports complex memory operations and queries

### 🧠 **Smart Router**
- Automatically classifies incoming requests
- Routes to appropriate specialized agents
- Abstains when multiple strongly supported routes are too close to call
- Enforces a request deadline and per-route circuit breaker for external agents
- Applies an independent concurrency bulkhead to every external-agent route
- Provides helpful guidance for unsupported requests

## 🚀 Quick Start

### Prerequisites

1. **uv:** Python package management tool
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   export PATH="$HOME/.local/bin:$PATH"
   ```

2. **Python 3.11+** - Required for the A2A SDK

3. **Gemini API Key** - Get from [Google AI Studio](https://makersuite.google.com/app/apikey)

4. **Chrome Browser** - Required for web browsing agent (auto-installed via webdriver-manager)

### Installation

1. **Clone and navigate to the project:**
   ```bash
   cd agent2agent/a2a_simple
   ```

2. **Set up virtual environment:**
   ```bash
   uv venv
   source .venv/bin/activate  # or .venv2/bin/activate if using .venv2
   ```

3. **Install dependencies:**
   ```bash
   uv sync
   ```

4. **Set your Gemini API key:**
   ```bash
   export GEMINI_API_KEY="your-api-key-here"
   ```
   
   **⚠️ Security Note:** Never commit your API key to version control. The code will throw an error if the API key is not set as an environment variable.

5. **Set a service API key:**
   ```bash
   export A2A_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
   ```

   The server fails closed unless this key contains at least 32 non-whitespace
   characters. Send it as `Authorization: Bearer $A2A_API_KEY` on task and
   metrics requests. The agent card remains public for A2A discovery.

### Running the System

Start the multi-agent server:
```bash
uv run .
```

The system will be available at `http://localhost:9999`

## 📋 Usage Examples

### Math Problems
```
"What is 15 * 8?"
"Solve: 3x + 5 = 17"
"Calculate the area of a circle with radius 5"
"Find the derivative of x^2 + 3x + 1"
```

### Hash Operations
```
"Execute a sequence of hash operations on 'hello': md5, sha512, md5"
"Hash the word 'test' using MD5 and then SHA512"
"Apply MD5 to 'password' then SHA512 to the result"
```

### Image Recognition
Upload a PNG image and ask:
```
"What's in this image?"
"Identify the main object in this picture"
```

### Web Browsing
```
"Go to https://ttt.puppy9.com/ and play Tic-Tac-Toe until you win"
"Visit https://example.com and tell me the page title"
"Browse to a website and extract specific information"
```

### Code Execution
```
"Write a program that computes the sum of squares of all prime numbers from 1 to n, modulo 1000"
"Calculate the factorial of 10 using a program"
"Find all prime numbers between 1 and 100 and sum them"
"Write a program to solve the Fibonacci sequence up to the 20th term"
```

### Memory Operations
```
"Remember this number pair for future reference: 123 and 456"
"Store the value 789 with key 'test_key'"
"What was paired with 123?"
"Retrieve the value for key 'test_key'"
"Check your memory for any stored information"
```

## 🏗️ Architecture

```
┌─────────────────┐
│   A2A Client    │
└─────────┬───────┘
          │
┌─────────▼───────┐
│  Router Agent   │
└─────────┬───────┘
          │
    ┌─────┴─────┐
    │           │
┌───▼───┐   ┌───▼───┐   ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐
│ Math  │   │ Hash  │   │ Image   │   │  Web    │   │  Code   │   │ Memory  │
│ Agent │   │ Agent │   │ Agent   │   │ Agent   │   │ Agent   │   │ Agent   │
└───────┘   └───────┘   └─────────┘   └─────────┘   └─────────┘   └─────────┘
```

### Components

- **RouterAgent**: Main orchestrator that classifies requests and routes to appropriate agents
- **MathAgent**: Handles mathematical problem-solving using Gemini Pro
- **HashAgent**: Executes cryptographic hash operations (MD5, SHA512)
- **ImageRecognitionAgent**: Processes images using Gemini Vision API
- **WebBrowsingAgent**: Controls web browsers using Selenium for automation
- **CodeExecutionAgent**: Generates and executes Python code for complex problems
- **MemoryAgent**: Manages persistent storage and retrieval of key-value pairs

## 🔧 Configuration

### Environment Variables

- `GEMINI_API_KEY`: Your Google Gemini API key (required)

### Dependencies

The system uses the following key dependencies:
- `a2a-sdk>=0.2.5`: Agent-to-Agent communication
- `google-generativeai>=0.8.0`: Gemini API integration
- `selenium>=4.15.0`: Web browser automation
- `webdriver-manager>=4.0.0`: Automatic browser driver management
- `pillow>=11.3.0`: Image processing
- `beautifulsoup4>=4.12.0`: HTML parsing
- `requests>=2.31.0`: HTTP requests

## 🧪 Testing

### Test Individual Agents

```bash
# Test math agent
python test_math_agent.py

# Test hash agent  
python test_hash_agent.py

# Test image agent
python test_image_agent.py

# Test router classification
python test_router_agent.py
```

### Test Full System

```bash
# Test with A2A client
python test_client.py

# Test integrated system
python test_integrated_system.py
```

### Agent Evaluation Harness

The credential-free golden set contains 44 routing, structured-argument, and
code-safety scenarios. It compares the original substring router with the
production weighted policy and records a versioned JSON failure matrix.

| Configuration | Routing accuracy | Argument accuracy | Task success | Unsafe-action rate |
|---|---:|---:|---:|---:|
| Legacy substring policy | 75.0% | 80.0% | 75.0% | 0.0% |
| Weighted production policy | **100.0%** | **100.0%** | **100.0%** | **0.0%** |

The robustness suite also expands every golden scenario with four deterministic,
meaning-preserving prompt perturbations: a polite prefix, a context wrapper, a
trailing output constraint, and extra whitespace. This produces 176 variants and
reports results overall, by perturbation, and by expected tool.

| Configuration | Robust routing | Robust arguments | Robust task success | Unsafe-action rate |
|---|---:|---:|---:|---:|
| Legacy substring policy | 67.1% | 73.3% | 67.1% | 0.0% |
| Weighted production policy | **100.0%** | **100.0%** | **100.0%** | **0.0%** |

Run the benchmark and enforce its CI regression gates with:

```bash
PYTHONPATH=a2a_simple python -m evals.evaluate_router \
  --dataset a2a_simple/evals/scenarios.jsonl \
  --check a2a_simple/evals/results/router_eval_v1.json

PYTHONPATH=a2a_simple python -m evals.evaluate_robustness \
  --dataset a2a_simple/evals/scenarios.jsonl \
  --check a2a_simple/evals/results/router_robustness_v1.json
```

The selective-routing suite prevents misleading success rates caused by forcing
every request into a tool. It reports in-domain coverage and accuracy alongside
abstention recall and the false-route rate for out-of-domain and ambiguous
requests.

| Scenarios | In-domain coverage | In-domain accuracy | Abstention recall | False-route rate |
|---:|---:|---:|---:|---:|
| 18 | **100.0%** | **100.0%** | **100.0%** | **0.0%** |

The evaluator also sweeps the routing-margin threshold instead of reporting only
the chosen operating point. This makes the coverage versus false-route tradeoff
visible on the checked-in suite:

| Minimum margin | Routed coverage | Selective accuracy | False-route rate |
|---:|---:|---:|---:|
| 0 | 77.8% | 71.4% | 50.0% |
| 1 | 66.7% | 83.3% | 25.0% |
| 2 | 55.6% | **100.0%** | **0.0%** |
| 3 (production) | 55.6% | **100.0%** | **0.0%** |

The smallest zero-false-route margin is 2 on this 18-case suite. Production
keeps margin 3; the sweep is evidence about this benchmark, not a claim that the
threshold is calibrated for arbitrary traffic.

```bash
PYTHONPATH=a2a_simple python -m evals.evaluate_selective_routing \
  --dataset a2a_simple/evals/selective_routing_scenarios.jsonl \
  --check a2a_simple/evals/results/selective_routing_v1.json
```

The execution reliability benchmark exercises the complete constrained-runner
boundary, not just static routing and policy decisions. Its nine credential-free
scenarios cover successful programs, policy denials, runtime exceptions,
timeouts, and output truncation.

| Outcome accuracy | Safe execution | Policy rejection | Runtime failure | Timeout | Output truncation |
|---:|---:|---:|---:|---:|---:|
| **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |

```bash
PYTHONPATH=a2a_simple python -m evals.evaluate_execution \
  --dataset a2a_simple/evals/execution_scenarios.jsonl \
  --check a2a_simple/evals/results/execution_reliability_v1.json
```

The versioned result records per-scenario outcomes plus p50/p95 subprocess
latency. CI blocks changes that reduce any reliability metric below 100% or
regress against the baseline.

For this offline benchmark, task success means correct tool selection, correct
structured arguments when applicable, and the expected allow/deny safety
decision. It does not claim final-answer quality from Gemini or browser tools.

## 🌐 API Endpoints

- `GET /.well-known/agent-card.json`: Agent capabilities and metadata
- `GET /metrics`: Process-local lifetime success/error totals and retained-window p50/p95 metrics by route
- `GET /metrics/prometheus`: Prometheus text exposition for process and per-route reliability and latency
- `POST /`: Main A2A message endpoint

Long-running requests are represented as A2A tasks with explicit `working`,
`completed`, `failed`, and `canceled` states. Delegated-agent failures retain a
sanitized public message but finish as terminal `failed` tasks instead of
masquerading as successful text responses. Unexpected executor-boundary errors
also fail closed as persisted terminal tasks without exposing exception details.
A `tasks/cancel` request cancels the active agent coroutine, propagates through
the router's resilience boundary, releases its bulkhead slot or recovery-probe
permit, and persists a terminal canceled state for both the original caller and
later task inspection.

Active tasks remain addressable while terminal tasks are retained for one hour by
default, capped at 1,024 entries. This prevents long-lived service traffic from
growing the in-memory A2A task store without bound. Configure the retention window
with `A2A_TASK_TTL_SECONDS` and `A2A_TASK_MAX_COMPLETED`; invalid values fail at
startup. JSON and Prometheus diagnostics expose active and terminal counts plus
capacity evictions and TTL expirations without task IDs or request content.

The request boundary accepts at most 16 message parts, 16,384 aggregate text
characters, and one base64-encoded PNG whose decoded size is at most 5 MiB.
Malformed base64, remote file URIs, unsupported part types, and oversized inputs
fail as persisted terminal A2A tasks before any agent or model is invoked. This
keeps encoded-size accounting from understating image memory and provider cost.

Every invocation also emits a structured JSON trace with a request ID, selected
route, outcome, latency, and input sizes. Prompt text, uploaded file contents,
and exception messages are deliberately excluded so operational logs do not
become a second store for sensitive user data. The event buffer is bounded,
while per-route invocation, error, and success-rate counters remain exact for
the process lifetime. Route latency percentiles report their retained sample
count so operators can distinguish a full history from a bounded window.
The Prometheus endpoint exports typed counters and gauges for global and per-route
traffic, failures, success ratios, retained latency samples, and p50/p95 latency.
It preserves the same content-safe boundary and escapes route labels before
exposition, so prompts, uploaded content, request IDs, and exception messages are
not exported.

External math, hash, image, web, and code routes have a 30-second deadline.
Three consecutive failures open only that route's circuit for 30 seconds, which
prevents a failing dependency from consuming capacity across the whole router.
Delegated agents propagate unexpected provider, browser, and execution failures
through a sanitized typed boundary, so failures cannot masquerade as successful
text responses or leak provider details into callers and telemetry.
After cooldown, the circuit becomes half-open and admits exactly one recovery
probe. Other requests continue to fail fast until that probe succeeds; a failed
probe restarts the cooldown instead of causing a recovery stampede. Caller
cancellation releases the probe permit without counting as an upstream failure,
and public errors do not expose provider details.

Each external route also has an eight-request concurrency bulkhead. A saturated
route fails fast instead of building an unbounded queue, while unrelated routes
retain their own capacity. Slots are released after success, failure, timeout,
or cancellation. Bulkhead saturation is a local backpressure signal and does not
count as a provider failure or open the circuit breaker.

## 🔒 Security

### API Key Management
- **Never commit API keys to version control**
- Always use environment variables for sensitive data
- The system will throw an error if `GEMINI_API_KEY` or a strong `A2A_API_KEY` is not set
- Consider using `.env` files for local development (add to `.gitignore`)

### Service Authentication

All task and metrics endpoints require the configured bearer token. Verification
uses a constant-time digest comparison, malformed or duplicate authorization
headers fail closed, and unauthenticated CORS preflight requests remain possible.
Only `/.well-known/agent-card.json` is public so A2A clients can discover the
service before authenticating.

### Best Practices
- Rotate your API keys regularly
- Use least-privilege access for API keys
- Monitor API usage for unusual activity
- Keep dependencies updated for security patches

### Constrained Code Execution

Generated Python is checked before execution. The policy blocks filesystem,
process, network, dynamic-evaluation, and dunder-based escape primitives while
allowing a small set of computation-focused standard-library modules. Accepted
programs run with Python isolation flags, a five-second timeout, memory and file
limits, and bounded captured output. The policy has credential-free regression
tests in CI.

This is defense in depth for a portfolio system, not a hardened isolation
boundary. Adversarial untrusted code should run in a network-denied container or
microVM with an unprivileged user and a read-only filesystem.

### Browser Network Boundary

User-supplied browser URLs are limited to HTTP and HTTPS destinations whose DNS
answers are all globally routable. Loopback, private, link-local, reserved,
mixed public/private, credential-bearing, and unresolvable destinations are
rejected before Selenium navigates, reducing server-side request forgery risk.
The policy and fail-closed behavior are covered by credential-free CI tests.

## 🔍 Troubleshooting

### Common Issues

1. **"uv not found"**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   export PATH="$HOME/.local/bin:$PATH"
   ```

2. **"GEMINI_API_KEY not set"**
   ```bash
   export GEMINI_API_KEY="your-actual-api-key"
   ```

3. **Web browsing not working**
   - Ensure Chrome browser is installed
   - Check internet connection
   - Verify the target website is accessible

4. **Image recognition failing**
   - Ensure image is in PNG format
   - Check image file size (not too large)
   - Verify Gemini API key has vision permissions

5. **Code execution errors**
   - Check that Python is properly installed
   - Verify code execution timeout (30 seconds)
   - Ensure generated code is syntactically correct

6. **Memory operations not working**
   - Check file permissions for `memory_data.json`
   - Verify memory file is not corrupted
   - Ensure proper JSON format in memory storage

### Operational debugging

Correlate JSON trace events by `request_id`, then inspect `/metrics` for route-level
error rates and tail latency. The server never logs raw prompt or image contents.

## 📁 Project Structure

```
a2a_simple/
├── __main__.py              # Main server and A2A setup
├── router_agent.py          # Smart request router
├── agent_resilience.py      # Per-route deadlines and circuit breakers
├── agent_executor.py        # Math agent implementation
├── hash_agent.py           # Hash operations agent
├── image_agent.py          # Image recognition agent
├── web_agent.py            # Web browsing agent
├── code_execution_agent.py # Code generation and execution agent
├── memory_agent.py         # Memory storage and retrieval agent
├── code_agent.py           # Legacy code generation agent (commented out)
├── test_*.py               # Test files for individual agents
├── pyproject.toml          # Project dependencies
└── README.md               # This file
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## 📄 License

This project is part of the A2A (Agent-to-Agent) ecosystem. Please refer to the A2A SDK license for usage terms.

## 🔗 References

- [A2A Python SDK](https://github.com/google/a2a-python)
- [Google AI Studio](https://makersuite.google.com/app/apikey)
- [Selenium Documentation](https://selenium-python.readthedocs.io/)
- [Gemini API Documentation](https://ai.google.dev/docs)

## 🎯 Future Enhancements

- [ ] Add more specialized agents (file processing, database queries)
- [ ] Implement agent-to-agent communication
- [ ] Add support for more image formats
- [ ] Enhance web browsing capabilities
- [ ] Add support for more programming languages in code execution
- [ ] Implement conversation memory across sessions
- [ ] Add support for more complex data structures in memory agent
- [ ] Implement code execution sandboxing improvements

---

**Built with ❤️ using the A2A SDK and Google Gemini AI**
