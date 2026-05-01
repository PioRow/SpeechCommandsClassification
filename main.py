from src import *
from src.data_loader import *
import torch
from experiments import warden_experiment,core_experiment,full_experiments
def main():
   warden_experiment.setup_experiment()
   core_experiment.setup_experiment()
   full_experiments.setup_raw_experiment()
   full_experiments.setup_oversampling_experiment()
   full_experiments.setup_undersampling_experiment()

if __name__ == '__main__':
    main()