In this document, we'll cover the recommended ways to tackle some of the outstanding problems outlined in issues with the [research topic label](https://github.com/ML4GW/DeepClean/issues?q=is%3Aopen+is%3Aissue+label%3A%22research+topic%22).
As prerequisites to making any contributions to the DeepClean codebase, please refer to the [CONTRIBUTING](../blob/main/CONTRIBUTING.md) document and the [README](../blob/main/README.md) for instructions on how to set up your repo and environment.

# Research guidelines
New research ideas should be linked to a specific issue, and the associated pull request should give an overview of the updated code which includes:
- the hypothesized solution to the corresponding issue
- how that hypothesis is implemented in the code
- experiments run to validate that hypothesis
- results from experiments and explanation of how they prove the hypothesis and address the related issue
- implications for O4 deployment of DeepClean: impacts on training/retraining time, inference latency, data collection/preprocessing/postprocessing, etc.
- new issues or directions stemming from the results of your experiments, if any

The philosophy of this repo is that the code in the `main` branch should contain all of the information necessary to produce results for the SOA of DeepClean, including any configs, contained in `[tool.typeo]` tables in the `pyproject.toml` associated with the experiment (more on this in the [Code overview](#Code-overview) section).
Do not include auxiliary config files for now-defunct experiments or standalone scratch Python code.
To the extent possible, try to use ML4GW tools like `pinto` for executing experiments and consider contributing additional Python-based tools for implementing new functionality, rather than writing long multi-step bash scripts.

# Experiment overview
The current version of the experimental pipeline is contained in [`projects/sandbox`](../blob/main/projects/sandbox). At a high level, it will
- train DeepClean on a specified stretch of archival data using a specified set of channels
- export DeepClean for as-a-service (aaS) inference to a specified directory
- perform inference using this aaS deployment and postprocess the results as if the data were being processed online
- analyze the resuls of this "online" cleaning to compare the ASDs of the raw and cleaned timeseries, publishing the results interactively to an HTML document
- uses an associated [GitHub workflow](../blob/main/.github/workflows/sandbox.yaml) to run when PRs are merged and publish this HTML document to this repo's [GitHub Page](http://ml4gw.github.io/DeepClean)

The inference portion of this pipeline makes certain assumptions about local data availability that are outlined in the associated [README](../blob/main/projects/sandbox/README.md#Running), which also contains information about how to execute the pipeline using `pinto`.
Inserting a step into this pipeline to download this data and prepare the necessary directories might be a useful step to insert in the pipeline for contributors who don't currently have this data.

This experimental framework is far from conclusive, and future frameworks might do well to incorporate [retraining](../issues/#3), [missing data imputation schemes](#20), more data (TODO: file issue for pseudo inference segfault issue and link here), and more informative metrics/analyses (partially covered in [issue #24](../issues/#24)).
However, it provides a good base to quickly try new ideas and get a sense for whether they might be worth implementing in such future frameworks.
Particularly motivated contributors might even consider implementing some of this additional functionality to make the results of their own experiments more conclusive.
If your experiment can't be covered by the existing experimental pipeline, consider creating a new `project` implementing your experiment and adding a [workflow](../blob/main/.github/workflows/sandbox.yaml) for executing it automatically on a remote machine every time a PR gets merged, so that novel results from your experiment achieved by new PRs can be pushed to a public webpage.

One major blindspot of this framework at present is the lack of automated [hyperparameter searching](../issues/#3).
Getting something implemented which can efficiently run distributed hyperparameter searches for _arbitrary_ training jobs will be very high value for ensuring that experiment results are not thrown off by lucky or unlucky choices of hyperparameters or biased, labor-intensive manual searches (which might be highly brittle to future changes).
The issue linked to above references a framework under development called `nonvex` for doing something like this, but something like [Ray Tune](https://pytorch.org/tutorials/beginner/hyperparameter_tuning_tutorial.html) might be simpler in the shorter term and could be implemented in a pretty straightfoward fashion in the `sandbox/train` job.

# Code overview
Implementing experiments in this repo requires a working understanding of how the existing code gets various things done, which will help guide where new ideas might be inserted.

## `typeo`
One of the key ingredients this repo relies upon in order to make functions and scripts modularized and extensible is a [`hermes`](https://github.com/fastmachinelearning/gw-iaas/tree/main/libs/hermes) library called [`typeo`](https://github.com/fastmachinelearning/gw-iaas/tree/main/libs/hermes/hermes.typeo).
Consult the README of the linked repo for more info, but the basic premise is that writing command line parsers for functions that you've already written is redundant and brittle and prone to errors.
`typeo` fixes this by exposing a function decorator `@typeo` which will use the function's argument annotations to build a command line parser for it that will execute and pass the parsed args into the function when the it's called without any arguments (as it is when a function is exposed as a script or wrapped in the `if __name__ == "__main__"` syntax).
It also contains some nifty functionality for exposing subcommands as keyword arguments to the `@typeo` decorator (see the examples [here](https://github.com/fastmachinelearning/gw-iaas/tree/main/libs/hermes/hermes.typeo#subcommands)) that we'll take advantage of a fair amount in this repo.
If you're ever wondering where something is happening, check to see if an function is wrapped with `typeo` somewhere.

## The architecture zoo
The [`deepclean.architectures`](../blob/main/libs/architectures) library contains all the network architectures currently under study for use on the DeepClean problem.
At present, there is only one member, the [`DeepCleanAE` architecture](../blob/main/libs/architectures/deepclean/architectures/convolutional_autoencoder.py#L48-98) representing the convolutional autoencoder described [[here|Training DeepClean#the-architecture]], which takes no arguments other than the number of witness channels.
In general, other architectures might be parameterized by other values (an in reality [this one should too](../issues/#34)) which will vary from model to model, but this `in_channels` argument will be required by _all_ architectures (at least any that we think might be worth pursuing).

Meanwhile, downstream modules which use these architectures (training, export, etc.) will be largely agnostic to these parameters: they're main interested in building a mapping from input kernels to an output kernel, and don't quite care what form that mapping takes.
The _users_ of these downstream modules will certainly care about these details, I might want to train an architecture with 8 layers instead of 5 layers for instance, but it would be nice to not have to rewrite the training module to accomodate the parameters of every single new architecture that we'd like to try.
For this reason, the `deepclean.architectures` library exposes a wrapper called [`architecturize`](../blob/main/libs/architectures/deepclean/architectures/__init__.py#L85) which can wrap any function containing an `architecture` argument and use `typeo` to expose a command line parser for that function which accepts an architecture name as a positional parameter, as well as its keyword arguments (besides `in_channels`) as command line arguments.
It will then use all of this to pass to the `architecture` argument of that function a `Callable` which accepts a number of channels as an input and returns a compiled `torch.nn.Module` architecture.

For example, let's implement a new architecture

```python
import torch


class MyNewArchitecture(torch.nn.Modules):
    def __init__(self, in_channels: int, num_layers: int, hidden_size: int):
        # do some construction of the architecture using these params
        self.layers = ...

    def forward(self, x):
        return self.layers(x)
```

to expose this architecture to downstream modules, all we would have to do is amend the top of `deepclean.architecures`'s `__init__.py` to look like

```python
import inspect

from .convolutional_autoencoder import DeepCleanAE
from .my_new_architecture import MyNewArchitecture

architectures = {"autoencoder": DeepCleanAE, "cool_new_arch": MyNewArchitecture}
```

then for example if we had a training script `train.py` which looked like

```python
from deepclean.architectures import architecturize


@architecturize
def train(architecture, num_channels: int, batch_size: int, learning_rate: float):
    network = architecture(num_channels)
    loss = do_some_training(network, batch_size, learning_rate)
    return loss

if __name__ == "__main__":
    train()
```

I could call this with either architecture just by running

```console
# note that the autoencoder architecture takes no additional args
python train.py --batch-size 32 --learning-rate 1e-3 --num-channels 21 autoencoder
```

or

```console
python train.py --batch-size 32 --learning-rate 1e-3 --num-channels 21 \
    cool-new-arch --num-layers 8 --hidden-size 128
```

This way, new architectures could be added without having to amend the `train` function at all! We can still even import this function and use it as-is

```python
from train import train
from deepclean.architectures import MyNewArchitecture
from hermes.typeo import typeo


@typeo
def hp_search_func(num_channels: int, batch_size: int, learning_rate: float):
    losses = {}
    for hidden_dim in [32, 64, 128]:
        # train expects a callable that maps from an int
        # to a module, so wrap this up as a lambda
        arch = lambda n: MyNewArchitecture(n, 8, hidden_dim)
        loss = train(arch, num_channels, batch_size, hidden_dim)
        losses[hidden_dim] = loss
    return sorted([(v, k) for k,v in losses.items()])[0]


if __name__ == "__main__":
    hp_search_func()
```

```console
python hp_search.py --num_channels 21 --batch-size 32 --learning-rate 1e-3
```

## The training function
The [`deepclean.trainer`](../blob/main/libs/trainer) library offers a suite of tools for training arbitrary DeepClean architectures implemented in the `deepclean.archictures` library.