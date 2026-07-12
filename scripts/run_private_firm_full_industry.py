from src.private_firm_full_industry import run


if __name__ == '__main__':
    artifacts = run()
    print(artifacts.summary)
