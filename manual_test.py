import asyncio
import random
from vector_borne_disease_control.client import VectorBorneDiseaseControlEnv
from vector_borne_disease_control.models import VectorBorneDiseaseControlAction, ActionType

BASE_URL = "http://localhost:8000"

def random_action(obs):
    action_type = random.choice([ActionType.SPRAY, ActionType.TRAP, ActionType.WAIT])
    zone_id = None
    if action_type in (ActionType.SPRAY, ActionType.TRAP):
        zone_id = random.choice(list(obs.zones.keys()))
    return VectorBorneDiseaseControlAction(action_type=action_type, zone_id=zone_id)


async def main():
    async with VectorBorneDiseaseControlEnv(base_url=BASE_URL) as env:
        print("=== Resetting environment ===")
        result = await env.reset()
        obs = result.observation
        print(f"Zones: {len(obs.zones)}, Spray: {obs.remaining_spray}, Traps: {obs.remaining_traps}")

        for step in range(10):
            action = random_action(obs)
            print(f"\n{'='*60}")
            print(f"Step {step + 1}: action={action.action_type.name}, zone_id={action.zone_id}")
            result = await env.step(action)
            obs = result.observation
            print(f"  Reward: {result.reward:.4f}  Done: {result.done}  Step: {obs.step}")
            print(f"  Avg infestation: {obs.cumulative_avg_infestation_rate:.4f}  Spray left: {obs.remaining_spray}  Traps left: {obs.remaining_traps}")

            print(f"\n  {'Zone':<6} {'Infest':>7} {'Pop':>8} {'Humid':>7} {'Temp':>7} {'Rain':>5} {'Trap':>5} {'Spray':>6}")
            print(f"  {'-'*56}")
            for zone_id, z in sorted(obs.zones.items()):
                trap_info = f"{z.trap_steps_remaining}s" if z.has_trap else "-"
                spray_info = f"{z.treatment_steps_remaining}s" if z.is_treated else "-"
                print(f"  {zone_id:<6} {z.infestation_rate:>7.3f} {z.population:>8} {z.humidity:>7.3f} {z.temperature:>7.1f} {z.rained:>5} {trap_info:>5} {spray_info:>6}")

            if result.done:
                print("\nEpisode done.")
                break


if __name__ == "__main__":
    asyncio.run(main())
