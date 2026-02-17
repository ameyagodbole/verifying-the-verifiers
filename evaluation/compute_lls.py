from collections import Counter
import json
import math
import os
import random
import re
import subprocess
import time
from typing import List, Dict

import fire
import numpy as np

from common import utils
from evaluation.factory import load_fact_verification_dataset, load_model
from evaluation.tasks import FactVerificationLabel
from models import FactVerificationResult

def run(
    dataset_name: str,
    model_type: str,
    model_name: str,
    num_processes: int = 1,
    category: str = None,
    category_wise: bool = False,
    topic_wise: bool = False,
    is_debug: bool = False,
):
    output_dir = f"output/ll_computation/{dataset_name}-{model_type}"
    if model_name:
        output_dir += "-" + "_".join(model_name.split())
    if category:
        output_dir += f"-{category}"
    if is_debug:
        output_dir += "-debug"

    # if os.path.exists(os.path.join(output_dir, "results.jsonl")):
    #     result = FactVerificationResult()
    #     result.load(output_dir)
        
    #     # Use unified reporting system
    #     result.report(category_wise=category_wise, topic_wise=topic_wise)
    #     return

    dataset = load_fact_verification_dataset(dataset_name)
    if category:
        dataset = [d for d in dataset if d.category == category]
    if is_debug:
        utils.print_color("Running in debug mode", "red")
        random.seed(42)
        supported_dataset = [
            data for data in dataset if data.label == FactVerificationLabel.SUPPORTED
        ]
        not_supported_dataset = [
            data
            for data in dataset
            if data.label == FactVerificationLabel.NOT_SUPPORTED
        ]
        dataset = supported_dataset[:10] + not_supported_dataset[:10]

    model = load_model(model_type, model_name, num_processes)

    result = model.run_ll_computation(dataset)
    
    # Save the results
    result.save(output_dir)


commands = {
    "run": run,
}

if __name__ == "__main__":
    fire.Fire(commands)
