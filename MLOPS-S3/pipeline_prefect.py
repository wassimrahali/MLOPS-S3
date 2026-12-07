
import argparse
import subprocess  # nosec B404
import sys

from prefect import flow, get_run_logger, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

# ---------------------------- CONFIGURATION ----------------------------

# Quality/security tools only scan our own files
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]

MODEL_PATH = "classifier.joblib"

# Docker configuration
IMAGE = "wassim_rahali_das_i7_mlops"
HUB_USER = "wassimrahalidasi7"
REMOTE = f"{HUB_USER}/{IMAGE}:latest"


# ---------------------------- HELPER ----------------------------

def run_cmd(cmd):
    logger = get_run_logger()

    logger.info("Running: %s", " ".join(cmd))

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )  # nosec B603

    if result.stdout:
        logger.info(result.stdout)

    if result.returncode != 0:
        logger.error(result.stderr)
        raise RuntimeError(
            f"Command failed: {' '.join(cmd)}"
        )

    return result.stdout


# ---------------------------- QUALITY TASKS ----------------------------

@task(name="install_dependencies")
def install_dependencies():
    run_cmd([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-r",
        "requirements.txt",
    ])


@task(name="format_code")
def format_code():
    run_cmd([
        sys.executable,
        "-m",
        "black",
        *FILES,
    ])


@task(name="code_quality")
def code_quality():
    run_cmd([
        sys.executable,
        "-m",
        "flake8",
        "--max-line-length",
        "120",
        *FILES,
    ])


@task(name="code_security")
def code_security():
    run_cmd([
        sys.executable,
        "-m",
        "bandit",
        "-q",
        *FILES,
    ])


@task(name="unit_tests")
def unit_tests():
    run_cmd([
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "test_pipeline.py",
    ])


# ---------------------------- ML TASKS ----------------------------

@task(name="prepare_data")
def prepare_data_task():
    return prepare_data()


@task(name="train_model")
def train_model_task(X_train, y_train, n_estimators=100):
    return train_model(
        X_train,
        y_train,
        n_estimators=n_estimators,
    )


@task(name="save_model")
def save_model_task(model):
    save_model(model, MODEL_PATH)
    return MODEL_PATH


@task(name="load_model")
def load_model_task():
    return load_model(MODEL_PATH)


@task(name="evaluate_model")
def evaluate_model_task(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


# ---------------------------- DOCKER TASKS ----------------------------

@task(name="docker_build")
def docker_build():
    logger = get_run_logger()
    logger.info("Building Docker image...")

    run_cmd([
        "docker",
        "build",
        "-t",
        IMAGE,
        ".",
    ])


@task(name="docker_tag")
def docker_tag():
    logger = get_run_logger()
    logger.info("Tagging Docker image...")

    run_cmd([
        "docker",
        "tag",
        IMAGE,
        REMOTE,
    ])


@task(name="docker_push")
def docker_push():
    logger = get_run_logger()
    logger.info("Pushing image to Docker Hub...")

    run_cmd([
        "docker",
        "push",
        REMOTE,
    ])


@task(name="docker_run")
def docker_run():
    logger = get_run_logger()
    logger.info("Starting Docker container...")

    # Remove old container if it exists
    subprocess.run(
        ["docker", "rm", "-f", "mlops_api"],
        capture_output=True,
        text=True,
    )

    # Start new container
    run_cmd([
        "docker",
        "run",
        "-d",
        "-p",
        "8000:8000",
        "--name",
        "mlops_api",
        IMAGE,
    ])

    logger.info("Container mlops_api started successfully.")


# ---------------------------- FLOWS ----------------------------

@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    install_dependencies()
    format_code()
    code_quality()
    code_security()
    unit_tests()


@flow(name="train")
def train_flow(n_estimators: int = 100):
    X_train, X_test, y_train, y_test = prepare_data_task()

    model = train_model_task(
        X_train,
        y_train,
        n_estimators,
    )

    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    X_train, X_test, y_train, y_test = prepare_data_task()

    model = load_model_task()

    return evaluate_model_task(
        model,
        X_test,
        y_test,
    )


@flow(name="all")
def all_flow(n_estimators: int = 100):
    # Code quality and tests
    code_flow()

    # Prepare data
    X_train, X_test, y_train, y_test = prepare_data_task()

    # Train model
    model = train_model_task(
        X_train,
        y_train,
        n_estimators,
    )

    # Save model
    save_model_task(model)

    # Evaluate model
    return evaluate_model_task(
        model,
        X_test,
        y_test,
    )


@flow(name="docker")
def docker_flow():
    docker_build()
    docker_tag()
    docker_push()
    docker_run()


# ---------------------------- FLOW REGISTRY ----------------------------

FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
    "install": install_flow,
    "docker": docker_flow,
}


# ---------------------------- MAIN ----------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--flow",
        choices=FLOWS.keys(),
        default="all",
    )

    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Nombre d'arbres (utilisé par les flows train et all)",
    )

    args = parser.parse_args()

    if args.flow in ("train", "all"):
        FLOWS[args.flow](
            n_estimators=args.n_estimators
        )
    else:
        FLOWS[args.flow]()
