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

```cpp
 /// create net
 /// @param[in] jnNet - network architecture in JSON
 /// @param[out] out_err - parse error jnNet. "" - ok. The memory is allocated by the user  
 /// @param[in] statusCBack - callback state. Not necessary  
 /// @param[in] udata - user data. Not necessary
 /// @return object net
 SKYNET_API skyNet snCreateNet(const char* jnNet,
                               char* out_err /*sz 256*/,
                               snStatusCBack = nullptr,  
                               snUData = nullptr);
```

Example: 
```cpp
    stringstream ss;
    ss << "{"

        "\"BeginNet\":"
        "{"
        "\"NextNodes\":\"C1\""
        "},"

        "\"Nodes\":"
        "["

        "{"
        "\"NodeName\":\"C1\","
        "\"NextNodes\":\"P1\","
        "\"OperatorName\":\"Convolution\","
        "\"OperatorParams\":{\"kernel\":\"32\"}"
        "},"

        "{"
        "\"NodeName\":\"P1\","
        "\"NextNodes\":\"F1\","
        "\"OperatorName\":\"Pooling\""
        "},"

        "{"
        "\"NodeName\":\"F1\","
        "\"NextNodes\":\"F3\","
        "\"OperatorName\":\"FullyConnected\","
        "\"OperatorParams\":{\"kernel\":\"128\","
                            "\"batchNormType\":\"beforeActive\"}"
        "},"

        "{"
        "\"NodeName\":\"F3\","
        "\"NextNodes\":\"LS\","
        "\"OperatorName\":\"FullyConnected\","
        "\"OperatorParams\":{\"kernel\":\"10\","
                            "\"weightInitType\":\"uniform\","
                            "\"activeType\":\"none\"}"
        "},"

        "{"
        "\"NodeName\":\"LS\","
        "\"NextNodes\":\"EndNet\","
        "\"OperatorName\":\"LossFunction\","
        "\"OperatorParams\":{\"lossType\":\"softMaxToCrossEntropy\"}"
        "}"

        "],"

        "\"EndNet\":"                      
        "{"
        "\"PrevNode\":\"LS\""              
        "}"
        "}";

    char err[256]; err[0] = '\0';
    auto snet = SN_API::snCreateNet(ss.str().c_str(), err);
```
Let's examine the JSON example schema. 
```json
 "\"BeginNet\":"
        "{"
        "\"NextNodes\":\"C1\""
        "}"
```
First comes the node beginning of the network. Has a strictly defined name "BeginNet". There must be only one in the scheme.<br/>The 'NextNodes' field sets the following network nodes through a space.  No other field has a node.
```json
 "\"Nodes\":"
        "["
         .
         .
        "]"  
```
Next is a list of network hosts. 
```json
 "{"
        "\"NodeName\":\"F1\","
        "\"NextNodes\":\"F3\","
        "\"OperatorName\":\"FullyConnected\","
        "\"OperatorParams\":{\"kernel\":\"128\","
                            "\"batchNormType\":\"beforeActive\"}"
 "}"
```
Each node has the same set of fields:
* 'NodeName' - name of the current node. Can be arbitrary
* 'NextNodes' - the names of the following nodes through a space
* 'OperatorName' - the name of the operator of the node. Specific value
* 'OperatorParams' - parameters of the operator of the node. Specific values

```json
  "\"EndNet\":"                      
        "{"
        "\"PrevNode\":\"LS\""              
        "}"        
```
At the end, after the list of layers, there should be a node 'EndNet'.<br/>
It has only one 'PrevNode' field - the name of the previous single node.

#### Load-weight


   