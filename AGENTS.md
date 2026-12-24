# AGENTS.md — model-trainer

The model factory — teaches small AI models new skills and personalities on
rented cloud GPUs, without babysitting.

## Operate model (fleet law)

- **There is no deploy key.** You push the code; CI/CD builds via the
  Forgejo runner; GitOps deploys via Flux — `git push` is the deploy
  trigger. Nothing deploys from this box.
- All work happens via the release train, never on the dev box.