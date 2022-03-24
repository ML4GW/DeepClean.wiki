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

## The loss function
