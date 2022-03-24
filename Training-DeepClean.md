# Training DeepClean
## The problem statement
The process DeepClean is tasked with modelling is fundamentally a sequence-to-sequence problem: given a timeseries of witness channel observations, what is the timeseries of noise I expect to observe in the gravitational wave strain channel?
Unfortunately, we can only get our hands on the witness channel observations!
If we knew which parts of the strain we observed was noise and which parts were honest-to-goodness gravitational wave events, we wouldn't be here in the first place.

The DeepClean training procedure gets around this by taking advantage of a simple physical fact that most **noise regression** algorithms rely on: the witness channels are only correlated, or **coupled**, with the _noisy component_ of the strain channel.
Gravitational waves are so small by the time they reach Earth, their effect on the environmental conditions our witnesses monitor is more or less negligible.
Therefore, if we try to regress from the witness channels to the strain channel, our model will only be able to encode information the noise component of the strain channel, leaving the astrophysical signal untouched (if it's trained well anyway).

## The architecture
Of course, I don't need the entire (for our purposes infinite) timeseries of witnesses to make predictions _right now_: presumably there is some relatively small window over which witnessed samples are informative about the observed noise.
So DeepClean takes as input fixed length **kernels** of data, amounting to small snapshots of the timeseries at different moments in time, and attempts to predict the noise observed at the same snapshot in the strain channel.
How _long_ of a kernel you need, and whether that kernel needs to be the same size during both training and inference, is an open question that we'll address in more detail in a bit.
But you might imagine that it depends pretty heavily on what kind of information is contained in your witness channels (though there are other considerations that will become clear shortly).

So we need a network architecture that can efficiently model short-term correlations in a longer-term timeseries.
The architecture-of-choice for the moment for achieving this is a 1-dimensional convolutional autoencoder, which uses 1D convolutions to map the kernels of witness timeseries to a latent vector, then transposed convolutions to map that latent vector back to a single kernel of the same length as the inputs.
This architecture has the benefit of being _invariant_ with respect to the length of the input kernel: it encodes purely local information between the output and the inputs, and so (down to a limit) we can feed in kernels of any size and not lose any performance.
This is good for us because, for reasons that I promise I'm about to get to, it's often useful to use kernel lengths at training time that are much longer than those we might need during inference.
That said, there are good reasons to believe DeepClean might be _too_ local in the information it encodes (see the [open questions section](no link yet) for more).
However, it seems to perform well enough on the problem at hand that we're willing to live with it for now.

## The data
While we've already discussed what the timeseries DeepClean operates on represent, there still remains the practical question of _specifically_ which part of this timeseries is used to train it, and how does DeepClean ingest it.
DeepClean can be trained on any stretch of time with more than a few hundred seconds of valid data to learn from.
The longer the stretch, the more data DeepClean has to learn from, but in return the longer training takes and the more memory is required.
We typically find that for our application ~2000s of data (training and validation) is sufficient to get DeepClean to fit well in a reasonable amount of time, while allowing us to keep all of the data on the GPU in-memory to make data loading faster.
Typically in pratice, data from the requested stretch is read from NDS2 archives and cached locally for later use, with some fraction of the end of the segment reserved for validation.

Once the data is loaded into memory, all channels are resampled to the same rate so that we can form the nice, even, rectangular tensors that deep learning libraries love so much.
Each channel is normalized to have 0 mean and unit variance (see the discussion in [issue #20](../issues/20)), and filtering is applied to the strain channel to isolate just those frequency components believed to be witnessed by the... well, witnesses.
You might even consider this a good use of physical priors to regularize optimization if you were so inclined.

At data loading time, kernels are sampled from the in-memory timeseries at some fixed stride (i.e. not _every_ possible snapshot will end up as an input kernel, unless the stride is 1).
How large of a stride to use is another tradeoff between training time and quality of fit.
Smaller strides create more "samples" for the network to learn from, but at small strides those samples are highly redundant and don't provide much new information, so we just increase processing time without adding more information.
Understanding this tradeoff more thoroughly is one of the important [open questions](no link yet) we'd like to address.

Another important [open question](no link yet) around this sampling scheme is that at present, this sampling happens sequentially, there is no random shuffling at training time.
Why? Well it empirically seems to produce better results.
However, this goes against quite a bit of neural network training intuition.
To understand why, you can imagine each _batch_ as its own sort of "meta-sample" used for optimization, composed of smaller individual samples over whose individual information contributions the network averages.
When we randomly shuffle the dataset, we create combinatorially many meta-samples that each average different information and produce diverse gradient updates, helping to combat overfitting.
When we batch things sequentially, we're essentially downsizing our dataset by a factor of the batch size, forcing the network to learn from the same information over and over again.

## The loss function
