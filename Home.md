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

`       /// create net \\
        /// @param[in] jnNet - network architecture in JSON \\
        /// @param[out] out_err - parse error jnNet. "" - ok. The memory is allocated by the user \\
        /// @param[in] statusCBack - callback state. Not necessary
        /// @param[in] udata - user data. Not necessary
        SKYNET_API skyNet snCreateNet(const char* jnNet,
                                      char* out_err /*sz 256*/, 
                                      snStatusCBack = nullptr, 
                                      snUData = nullptr);
`
   