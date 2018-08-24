CONTENTS

***

1. Functions

Basic tasks that the network can solve: classification (multiclass and binary) and regression.<br/>
The calculation can be carried out on the CPU and GPU.
   
2. Description of the user interface
   * Create net 
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-low-level-native-interface#create-net) 
&nbsp; &nbsp; [C++](C-low-level-native-interface#create-net)
&nbsp; &nbsp; [C#](C#-interface#create-net)
&nbsp; &nbsp; [Python](Python-interface#create-net)
   * Training net
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-low-level-native-interface#training-net)
&nbsp; &nbsp; [C++](C-low-level-native-interface#training-net)
&nbsp; &nbsp; [C#](C#-interface#training-net)
&nbsp; &nbsp; [Python](Python-interface#training-net)
   * Save and load weight of layer
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-low-level-native-interface#save-and-load-weight-of-layer)
&nbsp; &nbsp; [C++](C-low-level-native-interface#save-and-load-weight-of-layer)
&nbsp; &nbsp; [C#](C#-interface#save-and-load-weight-of-layer)
&nbsp; &nbsp; [Python](Python-interface#save-and-load-weight-of-layer)
   * Set and get params of layer
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;&nbsp; [C native](C-low-level-native-interface#set-and-get-params-of-layer)
&nbsp; &nbsp; [C++](C-low-level-native-interface#set-and-get-params-of-layer)
&nbsp; &nbsp; [C#](C#-interface#set-and-get-params-of-layer)
&nbsp; &nbsp; [Python](Python-interface#set-and-get-params-of-layer)
   * Monitoring gradients and weights
&nbsp; &nbsp; &nbsp;[C native](C-low-level-native-interface#monitoring-gradients-and-weights)
&nbsp; &nbsp; [C++](C-low-level-native-interface#monitoring-gradients-and-weights)
&nbsp; &nbsp; [C#](C#-interface#monitoring-gradients-and-weights)
&nbsp; &nbsp; [Python](Python-interface#monitoring-gradients-and-weights)

3. Operators
   * Input
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;       [C native](C-low-level-native-interface#input)
&nbsp; &nbsp; [C++](C-low-level-native-interface#input)
&nbsp; &nbsp; [C#](C#-interface#input)
&nbsp; &nbsp; [Python](Python-interface#input) 
   * Output
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-low-level-native-interface#output)
&nbsp; &nbsp; [C++](C-low-level-native-interface#output)
&nbsp; &nbsp; [C#](C#-interface#output)
&nbsp; &nbsp; [Python](Python-interface#output) 
   * FullyConnected 
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-low-level-native-interface#fullyconnected)
&nbsp; &nbsp; [C++](C-low-level-native-interface#fullyconnected)
&nbsp; &nbsp; [C#](C#-interface#fullyconnected)
&nbsp; &nbsp; [Python](Python-interface#fullyconnected) 
   * Convolution
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-low-level-native-interface#convolution)
&nbsp; &nbsp; [C++](C-low-level-native-interface#convolution)
&nbsp; &nbsp; [C#](C#-interface#convolution)
&nbsp; &nbsp; [Python](Python-interface#convolution)
   * Pooling
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-low-level-native-interface#pooling)
&nbsp; &nbsp; [C++](C-low-level-native-interface#pooling)
&nbsp; &nbsp; [C#](C#-interface#pooling)
&nbsp; &nbsp; [Python](Python-interface#pooling) 
   * LossFunction
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-low-level-native-interface#lossfunction)
&nbsp; &nbsp; [C++](C-low-level-native-interface#lossfunction)
&nbsp; &nbsp; [C#](C#-interface#lossfunction)
&nbsp; &nbsp; [Python](Python-interface#lossfunction)  
   * Lock
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-low-level-native-interface#lock)
&nbsp; &nbsp; [C++](C-low-level-native-interface#lock)
&nbsp; &nbsp; [C#](C#-interface#lock)
&nbsp; &nbsp; [Python](Python-interface#lock)   
   * Summator
&nbsp; &nbsp;  &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;  &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-low-level-native-interface#summator)
&nbsp; &nbsp; [C++](C-low-level-native-interface#summator)
&nbsp; &nbsp; [C#](C#-interface#summator)
&nbsp; &nbsp; [Python](Python-interface#summator)
   * Switch
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-low-level-native-interface#switch)
&nbsp; &nbsp; [C++](C-low-level-native-interface#switch)
&nbsp; &nbsp; [C#](C#-interface#switch)
&nbsp; &nbsp; [Python](Python-interface#switch) 
   * Resize
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-low-level-native-interface#resize)
&nbsp; &nbsp; [C++](C-low-level-native-interface#resize)
&nbsp; &nbsp; [C#](C#-interface#resize)
&nbsp; &nbsp; [Python](Python-interface#resize) 
   * UserLayer
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[C native](C-low-level-native-interface#userlayer)
&nbsp; &nbsp; [C++](C-low-level-native-interface#userlayer)
&nbsp; &nbsp; [C#](C#-interface#userlayer)
&nbsp; &nbsp; [Python](Python-interface#userlayer) 

3. Examples of use 
   * MNIST
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; [C native](C-low-level-native-interface#mnist)
&nbsp; &nbsp; [C++](C-low-level-native-interface#mnist)
&nbsp; &nbsp; [C#](C#-interface#mnist)
&nbsp; &nbsp; [Python](Python-interface#mnist) 
