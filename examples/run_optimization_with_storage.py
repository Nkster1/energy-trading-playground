"""End-to-end optimization pipeline with CSV storage."""

import logging

from examples.run_optimization_e2e import main as run_optimization, make_optimization_input
from energy_trading.data.output_storage import OptimizationResultStorage

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    """Run optimization and save results to CSV."""
    result, opt_input, battery = run_optimization(horizon_days=3, battery_config="default")

    storage = OptimizationResultStorage(output_dir="data")
    run_config = {
        "horizon_days": 3,
        "battery_config": "default",
        "solve_time": result.solve_time,
        "objective_value": result.objective_value,
    }
    run_id = storage.save_results(
        optimization_result=result,
        batteries=[battery],
        forecasts=[opt_input],
        run_config=run_config,
    )
    logger.info(f"Results saved with run_id: {run_id}")
    return {"run_id": run_id, "result": result}


if __name__ == "__main__":
    main()
