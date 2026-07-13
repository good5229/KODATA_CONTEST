from src.private_firm_full_industry_train import run_monthly_horizons


if __name__ == "__main__":
    artifacts = run_monthly_horizons()
    print(artifacts["summary"].to_string(index=False))
