# SMC/ICT Automated Scanner

Multi-timeframe SMC/ICT trading scanner for XAUUSD (Gold).
Detects: **BoS → CHoCH → Fibonacci Zone → FVG → Entry**

## Quick Start

```bash
cd ~/.openclaw/workspaces/superagent/scripts/smc_scanner
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your Telegram bot token + chat ID

# Single scan (test)
python smc_scanner.py --once --no-send

# Single scan with Telegram alert
python smc_scanner.py --once

# Daemon mode (every 5 min)
python smc_scanner.py --daemon

# Custom interval (10 min)
python smc_scanner.py --daemon --interval 600

# Specific TF only
python smc_scanner.py --once --tf 4h 1h

# JSON output
python smc_scanner.py --once --json
```

## Framework (Operator's SMC/ICT Method)

```
STEP 1 — BoS (Break of Structure)     → STATE (persistent)
STEP 2 — CHoCH (Change of Character)   → EVENT (trigger)
STEP 3 — Fibonacci Zone (0.618–0.786)  → ENTRY ZONE
STEP 4 — FVG Check (optional)          → CONFLUENCE
STEP 5 — Entry (0.618% risk, 1:2 RR)  → EXECUTE
```

Each timeframe (4H, 1H, 30m, 15m, 5m) is an **independent** setup.

## Deploy as Systemd Service

```bash
sudo tee /etc/systemd/system/smc-scanner.service << 'EOF'
[Unit]
Description=SMC/ICT Trading Scanner
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/root/.openclaw/workspaces/superagent/scripts/smc_scanner
ExecStart=/usr/bin/python3 smc_scanner.py --daemon --interval 300
Restart=always
RestartSec=30
Environment=PATH=/usr/bin:/usr/local/bin

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable smc-scanner
sudo systemctl start smc-scanner
sudo journalctl -u smc-scanner -f
```

## Alert Format

```
🔔 SMC SIGNAL — XAUUSD 4h
━━━━━━━━━━━━━━━━━━━━━━━━
① BoS: bearish @ 3245.50
② CHoCH: LONG @ 3260.00
③ Fibo Entry: 3250.20 – 3255.80
   SL: 3240.00 | TP1: 3270.40 | TP2: 3280.00
   RR: 1:2.0
④ FVG: ✅ Ya
⑤ Status: ACTIVE
━━━━━━━━━━━━━━━━━━━━━━━━
Current: 3252.50
Risk: 0.618% | 2026-05-30 12:00
```

## Rate Limiting

- Max 1 alert per pair per TF per 4 hours
- Cooldown tracked in `active_signals.json`

## Files

- `smc_scanner.py` — main scanner
- `.env` — config (tokens, API keys)
- `active_signals.json` — cooldown state
- `scanner.log` — scan logs
