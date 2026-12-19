import json
import sys
from pathlib import Path

from src.registry.registry import REGISTRY, login

TARGETS = sys.argv[1:] or ["temperature", "aqi", "precipitation", "humidity"]


def main():
    index = json.loads((REGISTRY / "index.json").read_text())
    project = login()
    mr = project.get_model_registry()
    for target in TARGETS:
        meta = index[target]
        metrics = {"mae": meta["mae"], "rmse": meta["rmse"]}
        if meta["r2"] is not None:
            metrics["r2"] = meta["r2"]
        model = mr.python.create_model(
            name=f"agentweather_{target}",
            version=meta["version"],
            metrics=metrics,
            description=f"Karachi {target} 24h ahead, {meta['model']}",
        )
        folder = REGISTRY / target / f"v{meta['version']}"
        model.save(str(folder))
        print(f"{target}: uploaded v{meta['version']}", flush=True)
    for target in TARGETS + ["wind_speed", "wind_direction"]:
        models = mr.get_models(f"agentweather_{target}")
        versions = sorted(m.version for m in models)
        print(f"{target}: Hopsworks versions {versions}", flush=True)
    print("HOPSWORKS V2 UPLOAD OK")


if __name__ == "__main__":
    main()
