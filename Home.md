CONTENTS

***

1. [Functions](#Functions) 
   
2. [Description of the user interface](#Description-of-the-user-interface)
   * [CreateNet](#CreateNet)
   * [Load weight](#Load-weight)
   * [Save weight](#Save-weight)
   * [Evaluation of result](#Evaluation-of-result)
   * [Monitoring data](#Monitoring-data)

3. Operators
   * [Input](#Input-layer) 
   * [Output](#Output-layer) 
   * [FullyConnected](#FullyConnected-layer) 
   * [Convolution](#Convolution-layer) 
   * [Pooling](#Pooling-layer) 
   * [LossFunction](#LossFunction-layer) 
   * [Lock](#Lock-layer) 
   * [Summator](#Summator-layer) 
   * [Switch](#Switch-layer) 
   * [Resize](#Resize-layer) 
   * [UserLayer](#User-layer) 


3. Examples of use


### Functions

Basic tasks that the network can solve: tasks classification (multiclass and binary) and tasks regression.

The calculation can be carried out on the CPU and GPU.


### Description of the user interface

The library has a C interface. Input-output are serialized in JSON.


#### CreateNet

Creating a Network Architecture


   