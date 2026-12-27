# Keystone AI Trading Bot

Notes for working on this repo with Claude Code.

- Run `python -m pytest` before every commit.
- Never pick settings using the test period. Use the 2 years before it.
- If a setting was changed after seeing a test result, label the result as tuned.
- The bot can never use prices from the future. The tests check this.
- Keep explanations simple enough for a beginner.
- Simulations only. Never connect it to a real broker.
