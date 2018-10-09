The library has a C interface. Input-output are serialized in JSON.

 * [Create net](#create-net)
 * [Training net](#training-net)
 * [Architecture of net](#architecture-of-net)
 * [Save and load weight of layer](#save-and-load-weight-of-layer)
 * [Set and get params of layer](#set-and-get-params-of-layer)
 * [Monitoring gradients and weights](#monitoring-gradients-and-weights)

Operators
 * [Input](#input)
 * [Output](#output)
 * [FullyConnected](#fullyconnected)
 * [Convolution](#convolution)
 * [Deconvolution](#deconvolution)
 * [Pooling](#pooling)
 * [LossFunction](#lossfunction)
 * [Switch](#switch)
 * [Lock](#lock)
 * [Summator](#summator)
 * [Crop](#crop)
 * [Concat](#concat)
 * [Resize](#resize)
 * [UserLayer](#userlayer)

Examples of use 
 * [MNIST](#mnist)

***

#### Create net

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
                            "\"batchNorm\":\"beforeActive\"}"
        "},"

        "{"
        "\"NodeName\":\"F3\","
        "\"NextNodes\":\"LS\","
        "\"OperatorName\":\"FullyConnected\","
        "\"OperatorParams\":{\"kernel\":\"10\","
                            "\"weightInit\":\"uniform\","
                            "\"active\":\"none\"}"
        "},"

        "{"
        "\"NodeName\":\"LS\","
        "\"NextNodes\":\"EndNet\","
        "\"OperatorName\":\"LossFunction\","
        "\"OperatorParams\":{\"loss\":\"softMaxToCrossEntropy\"}"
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
First comes the node beginning of the network. Has a strictly defined name "BeginNet". There must be only one in the scheme.<br/>
The 'NextNodes' Indicates the next node to be transferred.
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
                            "\"batchNorm\":\"beforeActive\"}"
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

#### Training net

You can train a network in two ways:
* by calling one function 'snTraining'
* and by the standard way: forwarding the function 'snForward', calculating your own error, passing back the function 'snBackward'.

Let's see the first option.
```cpp
        /// training - a cycle forward-back with auto-correction of weights
        /// @param[in] skyNet - object net
        /// @param[in] lr - learning rate
        /// @param[in] isz - input layer size
        /// @param[in] iLayer - input layer        
        /// @param[in] osz - size of target and result. Sets for verification
        /// @param[out] outData - result, the size must match the markup. The memory is allocated by the user
        /// @param[in] targetData - target, the size must match the markup. The memory is allocated by the user
        /// @param[out] outAccurate - current accuracy
        /// @return true - ok
        SKYNET_API bool snTraining(skyNet, 
                                   snFloat lr,
                                   snLSize isz,
                                   const snFloat* iLayer,  
                                   snLSize osz,
                                   snFloat* outData,                                   
                                   const snFloat* targetData,
                                   snFloat* outAccurate);
```
The function takes a batch of input data and the target result.<br/>
Returns the result and the evaluation by a batch.<br/>
Accurate is calculated as: 
```
    snFloat* targetData = targetTens->getData();
    snFloat* outData = outTens->getData();
    
    size_t accCnt = 0, osz = outTens->size().size();
    for (size_t i = 0; i < osz; ++i){

        if (abs(outData[i] - targetData[i]) < 0.1)
            ++accCnt; 
    }

    return (accCnt * 1.F) / osz;
```

#### Architecture of net
Getting network structure in Json.
```cpp
/// get architecture of net
/// @param[in] skyNet - object net
/// @param[out] jnNet - architecture of net in JSON
/// @return true - ok
SKYNET_API bool snGetArchitecNet(skyNet,
    char** jnNet);
```

#### Save and load weight of layer

```cpp
        /// get weight of node
        /// @param[in] skyNet - object net
        /// @param[in] nodeName - name node
        /// @param[out] wsz - output size
        /// @param[out] wData - output data. First pass NULL, then pass it to the same 
        /// @return true - ok
        SKYNET_API bool snGetWeightNode(skyNet,
                                        const char* nodeName,
                                        snLSize* wsz,
                                        snFloat** wData);

        /// set weight of node
        /// @param[in] skyNet - object net
        /// @param[in] nodeName - name node
        /// @param[in] wsz - size
        /// @param[in] wData - weight        
        /// @return true - ok
        SKYNET_API bool snSetWeightNode(skyNet,
                                        const char* nodeName,
                                        snLSize wsz,
                                        const snFloat* wData);

```
After training, you want to save the weights, for this use the 'snGetWeightNode' function. It returns an array of weights for the selected node.<br/>
Before work, you can load the trained weights, use the 'snSetWeightNode' function. It takes an array of weights for the selected node.

```cpp
        /// save all weight's (and bnorm if exist) to file
        /// @param[in] skyNet - object net
        /// @param[in] filePath - path to file
        /// @return true - ok
        SKYNET_API bool snSaveAllWeightToFile(skyNet, const char* filePath);

        /// load all weight's (and bnorm if exist) from file
        /// @param[in] skyNet - object net
        /// @param[in] filePath - path to file
        /// @return true - ok
        SKYNET_API bool snLoadAllWeightFromFile(skyNet, const char* filePath);
```
Also you can save \ load all weights to disk. The functions 'snSaveAllWeightToFile' and 'snLoadAllWeightToFile'

#### Set and get params of layer

```cpp
        /// set params of node
        /// @param[in] skyNet - object net
        /// @param[in] nodeName - name node
        /// @param[in] jnParam - params of node in JSON. 
        /// @return true - ok
        SKYNET_API bool snSetParamNode(skyNet,
                                       const char* nodeName,
                                       const char* jnParam);
```
You can specify some parameters of the nodes after creating the network. To do this, call the 'snSetParamNode' function.

```cpp
       /// get params of node
        /// @param[in] skyNet - object net
        /// @param[in] nodeName - name node
        /// @param[out] jnParam - params of node in JSON. The memory is allocated by the user 
        /// @return true - ok
        SKYNET_API bool snGetParamNode(skyNet,
                                       const char* nodeName,
                                       char* jnParam /*minsz 256*/);
```
You can get the current node parameters using the 'snGetParamNode' function.

#### Monitoring gradients and weights

To find the current values of the node data, you can use the following functions:<br/>
'snGetWeightNode' - node weights<br/>
'snGetGradientNode' - node gradients<br/>
'snGetOutputNode' - output values of the node<br/>

You can also specify your own callback function, and insert your 'UserLayer' node after the node of interest.

```cpp
        /// userCallBack for 'userLayer' node
        /// @param[in] cbname - name user cback 
        /// @param[in] node - name node 
        /// @param[in] fwdBwd - current action forward(true) or backward(false)
        /// @param[in] insz - input layer size - receive from prev node
        /// @param[in] in - input layer - receive from prev node
        /// @param[out] outsz - output layer size - send to next node
        /// @param[out] out - output layer - send to next node
        /// @param[in] ud - aux used data
        typedef void(*snUserCBack)(const char* cbname,
                                   const char* node,
                                   bool fwdBwd,
                                   snLSize insz,
                                   snFloat* in,
                                   snLSize* outsz,
                                   snFloat** out,
                                   snUData ud);

        /// add user callBack for 'userLayer' node
        /// @param[in] skyNet - object net
        /// @param[in] cbName - name callBack
        /// @param[in] snUserCBack - callBack
        /// @param[in] snUData - user data
        /// @return true - ok
        SKYNET_API bool snAddUserCallBack(skyNet, const char* cbName, snUserCBack, snUData = nullptr);
```
Example:

```cpp
  
 void userCBack(const char* cbname,
                        const char* node,
                        bool fwdBwd,
                        snLSize insz,
                        snFloat* in,
                        snLSize* outsz,
                        snFloat** out,
                        snUData ud){
          "Your code"
        }

  int main(int argc, _TCHAR* argv[]){
   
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
        "\"NextNodes\":\"UserNd\","
        "\"OperatorName\":\"Convolution\","
        "\"OperatorParams\":{\"kernel\":\"28\", \"batchNorm\":\"beforeActive\","
        "\"freeze\":\"1\"}"
        "},"

        "{"
        "\"NodeName\":\"UserNd\","
        "\"NextNodes\":\"P1\","
        "\"OperatorName\":\"UserLayer\","
        "\"OperatorParams\":{\"cbackName\":\"ucb\"}"

        "},"

        "{"
        "\"NodeName\":\"P1\","
        "\"NextNodes\":\"F1\","
        "\"OperatorName\":\"Pooling\""
        "},"
         .
         . 
        char err[256]; err[0] = '\0';
        auto net = SN_API::snCreateNet(ss.str().c_str(), err);

        SN_API::snAddUserCallBack(net, "ucb", userCBack);
```
#### Input
The input node receives the user data, and transmits further along the chain.<br/>
```
 "BeginNet":
        {
        "NextNodes":"C1"
        }
```
There is one main input node, this is the beginning of the 'BeginNet' network,<br/> and there can be a number of additional input nodes.<br/>

```
"Nodes":[
 {
  "OperatorName":"Input"
  "NextNodes":".."
 }  
 .
 .       
```
Additional input nodes are specified in the 'Nodes' section.

```cpp
    /// set input node (relevant for additional inputs)
    /// @param[in] skyNet - object net
    /// @param[in] nodeName - name node
    /// @param[in] isz - data size
    /// @param[in] inData - data       
    /// @return true - ok
    SKYNET_API bool snSetInputNode(skyNet,
                                    const char* nodeName,
                                    snLSize isz,
                                    const snFloat* inData);
```
Set data to a node using the 'snSetInputNode' function.<br/>
Input nodes can not be specified as recipients from other nodes.<br/>
Input nodes do not have additional parameters.<br/>

#### Output
The output node of the network only receives the resulting data.<br/>
```
"EndNet":{
          "PrevNode":"LS"              
         } 
```
There is one main output node, and there may be additional output nodes.<br/>

```
"Nodes":[
 .
 . 
 {
  "OperatorName":"Output"
  "PrevNode":".."
 }        
```

Additional output nodes are specified in the 'Nodes' section.

```cpp
    /// get output node (relevant for additional inputs)
    /// @param[in] skyNet - object net
    /// @param[in] nodeName - name node
    /// @param[out] osz - data size
    /// @param[out] outData - data. First pass NULL, then pass it to the same 
    /// @return true - ok
    SKYNET_API bool snGetOutputNode(skyNet,
                                    const char* nodeName,
                                    snLSize* osz,
                                    snFloat** outData);
```
Get data from a node using the 'snGetOutputNode' function.<br/>
Output nodes can not transfer data to other nodes.<br/>
Output nodes do not have additional parameters.<br/>

#### FullyConnected

```     
"OperatorName":"FullyConnected",
"OperatorParams":{
 "kernel":"10",           Number of hidden neurons. !Required parameter (> 0)          
 "active":"relu",         Activation function type. Optional parameter
 "weightInit":"he",       Type of initialization of weights: "he", "lecun", "xavier" or "uniform". Optional parameter
 "batchNorm":"none",      Type of batch norm: "beforeActive", "postActive" or "none". Optional parameter
 "batchNormLr":"0.001",   Learning rate for batch norm coef. Optional parameter  [0..]
 "optimizer":"adam",      Optimizer of weights: "adam", "sgd", "sgdMoment", "adagrad" or "RMSprop". Optional parameter
 "decayMomentDW":"0.9",   Optimizer of weights moment change. Optional parameter  [0..1.F]
 "decayMomentWGr":"0.99", Optimizer of weights moment change of prev. Optional parameter  [0..1.F]
 "lmbRegular":"0.001",    Optimizer of weights l2Norm. Optional parameter  [0..1.F]
 "dropOut":"0.0",         Random disconnection of neurons. Optional parameter [0..1.F]
 "freeze":"0",            Do not change weights. Optional parameter [0/1]
 "mode":"CPU"             Сalculation mode: "CPU", "CUDA" or "OpenCL"(for the future). Optional parameter
 "gpuDeviceId":"0"        GPU Id. Optional parameter
 "gpuClearMem:0"          Clear memory GPU. Optional parameter [0/1]
 }        
```
The default parameters are specified.

#### Convolution

```     
"OperatorName":"Convolution",
"OperatorParams":{
 "kernel":"10",           Number of output layers. !Required parameter (> 0)     
 "fWidth":"3",            Width of mask. Optional parameter (> 0)   
 "fHeight":"3",           Height of mask. Optional parameter (> 0)   
 "padding:"0",            Padding around the edges. "-1" - the output layer will be the same size as the input. Optional parameter 
 "stride":"1",            Mask movement step. Optional parameter (> 0)   
 "dilate":"1",            Expansion mask. Optional parameter (> 0)
 "active":"relu",         Activation function type. Optional parameter 
 "weightInit":"he",       Type of initialization of weights: "he", "lecun", "xavier" or "uniform". Optional parameter
 "batchNorm":"none",      Type of batch norm: "beforeActive", "postActive" or "none". Optional parameter
 "batchNormLr":"0.001",   Learning rate for batch norm coef. Optional parameter [0..]
 "optimizer":"adam",      Optimizer of weights: "adam", "sgd", "sgdMoment", "adagrad" or "RMSprop". Optional parameter
 "decayMomentDW":"0.9",   Optimizer of weights moment change. Optional parameter [0..1.F]
 "decayMomentWGr":"0.99", Optimizer of weights moment change of prev. Optional parameter [0..1.F]
 "lmbRegular":"0.001",    Optimizer of weights l2Norm. Optional parameter [0..1.F]
 "dropOut":"0.0",         Random disconnection of neurons. Optional parameter [0..1.F]
 "freeze":"0"             Do not change weights. Optional parameter [0/1]
 "mode":"CPU"             Сalculation mode: "CPU", "CUDA" or "OpenCL"(for the future). Optional parameter
 "gpuDeviceId":"0"        GPU Id. Optional parameter 
 "gpuClearMem:0"          Clear memory GPU. Optional parameter [0/1]
 }        
```
The default parameters are specified.

#### Deconvolution

```     
"OperatorName":"Deconvolution",
"OperatorParams":{
 "kernel":"10",           Number of output layers. !Required parameter (> 0)     
 "fWidth":"3",            Width of mask. Optional parameter (> 0) 
 "fHeight":"3",           Height of mask. Optional parameter (> 0) 
 "stride":"1",            Mask movement step. Optional parameter (> 0)
 "active":"relu",         Activation function type. Optional parameter
 "weightInit":"he",       Type of initialization of weights: "he", "lecun", "xavier" or "uniform". Optional parameter
 "batchNorm":"none",      Type of batch norm: "beforeActive", "postActive" or "none". Optional parameter
 "batchNormLr":"0.001",   Learning rate for batch norm coef. Optional parameter [0..]
 "optimizer":"adam",      Optimizer of weights: "adam", "sgd", "sgdMoment", "adagrad" or "RMSprop". Optional parameter
 "decayMomentDW":"0.9",   Optimizer of weights moment change. Optional parameter [0..1.F]
 "decayMomentWGr":"0.99", Optimizer of weights moment change of prev. Optional parameter [0..1.F]
 "lmbRegular":"0.001",    Optimizer of weights l2Norm. Optional parameter [0..1.F]
 "dropOut":"0.0",         Random disconnection of neurons. Optional parameter [0..1.F]
 "freeze":"0"             Do not change weights. Optional parameter [0/1]
 "mode":"CPU"             Сalculation mode: "CPU", "CUDA" or "OpenCL"(for the future). Optional parameter
 "gpuDeviceId":"0"        GPU Id. Optional parameter
 "gpuClearMem:0"          Clear memory GPU. Optional parameter [0/1]
 }        
```
The default parameters are specified.

#### Pooling

```     
"OperatorName":"Pooling",
"OperatorParams":{
 "kernel":"2",           Square Mask Size. Optional parameter (> 0) 
 "pool":"max",           Operator Type: "max" or "avg". Optional parameter 
 "mode":"CPU"            Сalculation mode: "CPU", "CUDA" or "OpenCL"(for the future). Optional parameter
 "gpuClearMem:0"          Clear memory GPU. Optional parameter [0/1]
 }        
```
The default parameters are specified.<br/> 
If the mask does not completely enter the image, the image automatically extends around the edges.

#### LossFunction

Operator for automatic error calculation.<br/>
Depending on the network task being solved, supports the following types of errors:<br/>
 * "softMaxACrossEntropy" - for multiclass classification<br/>
 * "binaryCrossEntropy" - for binary classification<br/>
 * "regressionOLS" - regression of a function with least-squares estimation<br/>
 * "userLoss" - user operator<br/>

```     
"OperatorName":"LossFunction",
"OperatorParams":{
 "loss":"softMaxToCrossEntropy",   Error function type: "softMaxToCrossEntropy", "binaryCrossEntropy" or "regressionOLS" !Required parameter
}        
```
#### Switch

Operator for transferring data to several nodes at once.<br/>
Data can only be received from one node.<br/>

```
"OperatorName":"Switch",
"OperatorParams":{
 "nextWay":"..."     The following operators, through a space. Optional parameter
}     
```


Example: 

```cpp
stringstream ss;
    ss << "{"

        "\"BeginNet\":"
        "{"
        "\"NextNodes\":\"SW\""
        "},"

        "\"Nodes\":"
        "["

        "{"
        "\"NodeName\":\"SW\","
        "\"NextNodes\":\"C1 L1\","
        "\"OperatorName\":\"Switch\""
        "},"
       
        "{"                                            "{"
        "\"NodeName\":\"C1\","                         "\"NodeName\":\"L1\","
        "\"NextNodes\":\"P1\","                        "\"NextNodes\":\"F2\","
        "\"OperatorName\":\"Convolution\","            "\"OperatorName\":\"Lock\""
        "\"OperatorParams\":{\"kernel\":\"28\"}"       "},"
        "},"     
```

#### Lock

Operator to block further calculation at the current location.<br/>
It is designed for the ability to dynamically disconnect the parallel branches of the network during operation.

```     
"OperatorName":"Lock",
"OperatorParams":{
 "state":"lock"     Blocking activity: "lock" or "unlock". Optional parameter
}        
```
Example: 

```cpp
stringstream ss;
    ss << "{"

        "\"BeginNet\":"
        "{"
        "\"NextNodes\":\"C1 L1\""
        "},"

        "\"Nodes\":"
        "["
       
        "{"                                            "{"
        "\"NodeName\":\"C1\","                         "\"NodeName\":\"L1\","
        "\"NextNodes\":\"P1\","                        "\"NextNodes\":\"F2\","
        "\"OperatorName\":\"Convolution\","            "\"OperatorName\":\"Lock\""
        "\"OperatorParams\":{\"kernel\":\"28\"}"       "},"
        "},"                                          
       
        "{"                                            "{"
        "\"NodeName\":\"P1\","                         "\"NodeName\":\"F2\","
        "\"NextNodes\":\"O1\","                        "\"NextNodes\":\"O2\","
        "\"OperatorName\":\"Pooling\""                 "\"OperatorName\":\"FullyConnected\","
        "},"                                           "\"OperatorParams\":{\"kernel\":\"28\"}"
                                                       "}," 
      
        "{"                                            "{"
        "\"NodeName\":\"O1\","                         "\"NodeName\":\"O2\","   
        "\"PrevNode\":\"P1\","                         "\"PrevNode\":\"F2\","
        "\"OperatorName\":\"Output\""                  "\"OperatorName\":\"Output\""
        "},"                                           "},"
             
       "]"   
     "}"
```

#### Summator

The operator is designed to combine the values of two layers.<br/>
The consolidation can be performed by the following options: "summ", "diff", "mean".<br/>
**The dimensions of the input layers must be the same.**

```     
"OperatorName":"Summator",
"OperatorParams":{
 "type":"summ"     Unification options: "summ", "diff" or "mean". Optional parameter
}        
```
Example: 

```cpp
stringstream ss;
    ss << "{"

    "\"BeginNet\":"
        "{"
        "\"NextNodes\":\"C1 F1\""
        "},"

        "\"Nodes\":"
        "["
      
        "{"                                            "{"
        "\"NodeName\":\"C1\","                         "\"NodeName\":\"F1\","
        "\"NextNodes\":\"P1\","                        "\"NextNodes\":\"F2\","
        "\"OperatorName\":\"Convolution\","            "\"OperatorName\":\"FullyConnected\","
        "\"OperatorParams\":{\"kernel\":\"28\"}"       "\"OperatorParams\":{\"kernel\":\"28\"}"
        "},"                                           "},"
       
        "{"                                            "{"
        "\"NodeName\":\"P1\","                         "\"NodeName\":\"F2\","
        "\"NextNodes\":\"S1\","                        "\"NextNodes\":\"S1\","
        "\"OperatorName\":\"Pooling\""                 "\"OperatorName\":\"FullyConnected\","
        "},"                                           "\"OperatorParams\":{\"kernel\":\"28\"}"
                                                       "},"
        "{"
        "\"NodeName\":\"S1\","
        "\"NextNodes\":\"EndNet\","
        "\"OperatorName\":\"Summator\""
        "},"
     
      "]"

  "\"EndNet\":"
        "{"
        "\"PrevNode\":\"S1\""
        "},"
  "}"
```
#### Crop

ROI clipping in each image of each channel.<br/>

```
"OperatorName":"Crop",
"OperatorParams":{
 "roi":"x y w h"     region of interest, through a space. Required parameter (> 0)
}     
```

#### Concat

The operator connects the channels with multiple layers.<br/>

```
"OperatorName":"Concat",
"OperatorParams":{
  "sequence":"nd1 nd2.. "    gluing sequence
}      
```

#### Resize

Change the number of channels.<br/>
Works in conjunction with "Concat".<br/>

```
"OperatorName":"Resize",
"OperatorParams":{
 "fwdDiap: "0 0",     The range of layers to skip. Required parameter (> 0)
 "bwdDiap": "0 0"     
}     
```
Example: 

```cpp
stringstream ss;
    ss << "{"

    "\"BeginNet\":"
        "{"
        "\"NextNodes\":\"C1 C2\""
        "},"

        "\"Nodes\":"
        "["
      
        "{"                                            "{"
        "\"NodeName\":\"C1\","                         "\"NodeName\":\"C2\","
        "\"NextNodes\":\"R1\","                        "\"NextNodes\":\"R2\","
        "\"OperatorName\":\"Convolution\","            "\"OperatorName\":\"Convolution\","
        "\"OperatorParams\":{\"kernel\":\"40\"}"       "\"OperatorParams\":{\"kernel\":\"40\"}"
        "},"                                           "},"
              
        "{"                                            "{"
        "\"NodeName\":\"R1\","                         "\"NodeName\":\"R2\","
        "\"NextNodes\":\"CT\","                        "\"NextNodes\":\"CT\","
        "\"OperatorName\":\"Resize\""                  "\"OperatorName\":\"Resize\","
        "\"OperatorParams\":{\"fwdDiap\":\"0 40\","    "\"OperatorParams\":{\"fwdDiap\":\"0 40\","
                             \"bwdDiap\":\"0 40\" }"                        \"bwdDiap\":\"40 80\" }"       
        "},"                                           "},"

        "{"
        "\"NodeName\":\"CT\","
        "\"NextNodes\":\"EndNet\","
        "\"OperatorName\":\"Concat\""
        "\"OperatorParams\":{\"sequence\":\"R1 R2\"}
        "},"
     
      "]"

  "\"EndNet\":"
        "{"
        "\"PrevNode\":\"CT\""
        "},"
  "}"
```

#### UserLayer

Custom layer.<br/>
CallBack is set by the user, the "snAddUserCallBack" function

```     
"OperatorName":"UserLayer",
"OperatorParams":{
 "cbackName":" "     name callBack. Required parameter
}        
```

#### MNIST



