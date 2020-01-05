CONTENTS

***

1. Functions

Basic tasks that the network can solve: classification (multiclass and binary) and regression.<br/>
The calculation can be carried out on the CPU and GPU.

2. [Library architecture](#library-architecture)
   
3. Description of the user interface
   * Create net 
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-native-interface#create-net) 
&nbsp; &nbsp; [C++](CPP-interface#create-net)
&nbsp; &nbsp; [C#](C%23-interface#create-net)
&nbsp; &nbsp; [Python](Python-interface#create-net)
   * Training net
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-native-interface#training-net)
&nbsp; &nbsp; [C++](CPP-interface#training-net)
&nbsp; &nbsp; [C#](C%23-interface#training-net)
&nbsp; &nbsp; [Python](Python-interface#training-net)
   * Architecture of net
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-native-interface#architecture-of-net)
&nbsp; &nbsp; [C++](CPP-interface#architecture-of-net)
&nbsp; &nbsp; [C#](C%23-interface#architecture-of-net)
&nbsp; &nbsp; [Python](Python-interface#architecture-of-net)
   * Save and load weight of layer
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-native-interface#save-and-load-weight-of-layer)
&nbsp; &nbsp; [C++](CPP-interface#save-and-load-weight-of-layer)
&nbsp; &nbsp; [C#](C%23-interface#save-and-load-weight-of-layer)
&nbsp; &nbsp; [Python](Python-interface#save-and-load-weight-of-layer)
   * Set and get params of layer
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;&nbsp; [C native](C-native-interface#set-and-get-params-of-layer)
&nbsp; &nbsp; [C++](CPP-interface#set-and-get-params-of-layer)
&nbsp; &nbsp; [C#](C%23-interface#set-and-get-params-of-layer)
&nbsp; &nbsp; [Python](Python-interface#set-and-get-params-of-layer)
   * Monitoring gradients and weights
&nbsp; &nbsp; &nbsp;[C native](C-native-interface#monitoring-gradients-and-weights)
&nbsp; &nbsp; [C++](CPP-interface#monitoring-gradients-and-weights)
&nbsp; &nbsp; [C#](C%23-interface#monitoring-gradients-and-weights)
&nbsp; &nbsp; [Python](Python-interface#monitoring-gradients-and-weights)

4. Operators
   * Input
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;       [C native](C-native-interface#input)
&nbsp; &nbsp; [C++](CPP-interface#input)
&nbsp; &nbsp; [C#](C%23-interface#input)
&nbsp; &nbsp; [Python](Python-interface#input) 
   * Output
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-native-interface#output)
&nbsp; &nbsp; [C++](CPP-interface#output)
&nbsp; &nbsp; [C#](C%23-interface#output)
&nbsp; &nbsp; [Python](Python-interface#output) 
   * FullyConnected 
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-native-interface#fullyconnected)
&nbsp; &nbsp; [C++](CPP-interface#fullyconnected)
&nbsp; &nbsp; [C#](C%23-interface#fullyconnected)
&nbsp; &nbsp; [Python](Python-interface#fullyconnected) 
   * Convolution
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-native-interface#convolution)
&nbsp; &nbsp; [C++](CPP-interface#convolution)
&nbsp; &nbsp; [C#](C%23-interface#convolution)
&nbsp; &nbsp; [Python](Python-interface#convolution)
   * Deconvolution
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-native-interface#deconvolution)
&nbsp; &nbsp; [C++](CPP-interface#deconvolution)
&nbsp; &nbsp; [C#](C%23-interface#deconvolution)
&nbsp; &nbsp; [Python](Python-interface#deconvolution)
   * Pooling
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-native-interface#pooling)
&nbsp; &nbsp; [C++](CPP-interface#pooling)
&nbsp; &nbsp; [C#](C%23-interface#pooling)
&nbsp; &nbsp; [Python](Python-interface#pooling) 
   * LossFunction
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-native-interface#lossfunction)
&nbsp; &nbsp; [C++](CPP-interface#lossfunction)
&nbsp; &nbsp; [C#](C%23-interface#lossfunction)
&nbsp; &nbsp; [Python](Python-interface#lossfunction)  
   * Switch
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-native-interface#switch)
&nbsp; &nbsp; [C++](CPP-interface#switch)
&nbsp; &nbsp; [C#](C%23-interface#switch)
&nbsp; &nbsp; [Python](Python-interface#switch) 
   * Lock
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-native-interface#lock)
&nbsp; &nbsp; [C++](CPP-interface#lock)
&nbsp; &nbsp; [C#](C%23-interface#lock)
&nbsp; &nbsp; [Python](Python-interface#lock)   
   * Summator
&nbsp; &nbsp;  &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;  &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-native-interface#summator)
&nbsp; &nbsp; [C++](CPP-interface#summator)
&nbsp; &nbsp; [C#](C%23-interface#summator)
&nbsp; &nbsp; [Python](Python-interface#summator)
   * Crop
&nbsp; &nbsp;  &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;  &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-native-interface#crop)
&nbsp; &nbsp; [C++](CPP-interface#crop)
&nbsp; &nbsp; [C#](C%23-interface#crop)
&nbsp; &nbsp; [Python](Python-interface#crop)
   * Concat
&nbsp; &nbsp;  &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;  &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-native-interface#concat)
&nbsp; &nbsp; [C++](CPP-interface#concat)
&nbsp; &nbsp; [C#](C%23-interface#concat)
&nbsp; &nbsp; [Python](Python-interface#concat)
   * Resize
&nbsp; &nbsp;  &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;  &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-native-interface#resize)
&nbsp; &nbsp; [C++](CPP-interface#resize)
&nbsp; &nbsp; [C#](C%23-interface#resize)
&nbsp; &nbsp; [Python](Python-interface#resize)
   * Activation
&nbsp; &nbsp;  &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;  &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-native-interface#activation)
&nbsp; &nbsp; [C++](CPP-interface#activation)
&nbsp; &nbsp; [C#](C%23-interface#activation)
&nbsp; &nbsp; [Python](Python-interface#activation)
   * BatchNorm
&nbsp; &nbsp;  &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;  &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-native-interface#batchnorm)
&nbsp; &nbsp; [C++](CPP-interface#batchnorm)
&nbsp; &nbsp; [C#](C%23-interface#batchnorm)
&nbsp; &nbsp; [Python](Python-interface#batchnorm)
   * UserLayer
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-native-interface#userlayer)
&nbsp; &nbsp; [C++](CPP-interface#userlayer)
&nbsp; &nbsp; [C#](C%23-interface#userlayer)
&nbsp; &nbsp; [Python](Python-interface#userlayer) 

5. Examples of use 
   * MNIST
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-native-interface#mnist)
&nbsp; &nbsp; [C++](CPP-interface#mnist)
&nbsp; &nbsp; [C#](C%23-interface#mnist)
&nbsp; &nbsp; [Python](Python-interface#mnist) 

   * CIFAR-10
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C++](CPP-interface#cifar-10)
&nbsp; &nbsp; [C#](C%23-interface#cifar-10)
&nbsp; &nbsp; [Python](Python-interface#cifar-10) 

   * UNET-tiny
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C++](CPP-interface#unet-tiny)
&nbsp; &nbsp; [C#](C%23-interface#unet-tiny)
&nbsp; &nbsp; [Python](Python-interface#unet-tiny) 

   * ResNet50 (with weights from TF)
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp;&nbsp; &nbsp;&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C++](CPP-interface#resnet50)
&nbsp; &nbsp; [C#](C%23-interface#resnet50)
&nbsp; &nbsp; [Python](Python-interface#resnet50)

   * AutoEncoder
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C++](CPP-interface#autoencoder)
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;&nbsp; [Python](Python-interface#autoencoder) 

***

#### Library architecture

![](https://github.com/Tyill/skynet/blob/master/docs/architec.png)

The operations graph is implemented in snEngine.lib. <br/>
Branching creates a stream to each branch. <br/>
Connecting branches also creates a new thread for a common branch.<br/>
Streams are created once when creating a network.