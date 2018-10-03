The interface is available here: https://github.com/Tyill/skynet/tree/master/cpp

 * [Create net](#create-net)
 * [Training net](#training-net)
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

#### Create net

Creating a Network Architecture

```cpp
   class Net{
               
    public:

        Net(const std::string& jnNet = "", const std::string& weightPath = ""){
        
            if (!jnNet.empty())
                createNet(jnNet);

            if (net_ && !weightPath.empty())
                loadAllWeightFromFile(weightPath);            
        };
```

Example: 
```cpp
    namespace sn = SN_API;

    sn::Net snet;
    
    snet.addNode("Input", sn::Input(), "FC1")
        .addNode("FC1", sn::FullyConnected(125, sn::calcMode::CPU), "FC2")
        .addNode("FC2", sn::FullyConnected(10, sn::calcMode::CPU), "LS")
        .addNode("LS", sn::LossFunction(sn::lossType::softMaxToCrossEntropy), "Output");
```

#### Training net

You can train a network in two ways:
* by calling one function 'snTraining'
* and by the standard way: forwarding the function 'snForward', calculating your own error, passing back the function 'snBackward'.

Let's see the first option.
```cpp
         bool training(snFloat lr, Tensor& inTns, Tensor& outTns, Tensor& targetTns, snFloat& outAccurate){

            if (!net_ && !createNet()) return false;

            return snTraining(net_, lr, inTns.size(), inTns.data(), 
                outTns.size(), outTns.data(),
                targetTns.data(), &outAccurate);
        }
```
Example: 
```cpp
 float accurat = 0;
        snet.training(lr,
            sn::Tensor(sn::snLSize(w, h, d, batchSz), inLayer),
            sn::Tensor(sn::snLSize(w1, h1, d, batchSz), outLayer),
            sn::Tensor(sn::snLSize(w1, h1, d, batchSz), targetLayer),
            accurat);

        accuratSumm += accurat;     
        cout << k << " metrix " << accuratSumm / k << " " << snet.getLastErrorStr() << endl;
```
The function takes a batch of input data and the target result.<br/>
Returns the result and the evaluation by a batch.

#### Save and load weight of layer

```cpp
         bool saveAllWeightToFile(const std::string& path){

            if (!net_) return false;

            return snSaveAllWeightToFile(net_, path.c_str());
        }

        bool loadAllWeightFromFile(const std::string& path){

            if (!net_ && !createNet()) return false;

            return snLoadAllWeightFromFile(net_, path.c_str());
        }     
```

#### Set and get params of layer

```cpp
         template<typename T> 
        Net& addNode(const std::string& name, T& nd, const std::string& nextNodes){
                        
            nodes_.push_back(node{ name, nd.name(), nd.getParamsJn(), nextNodes });
            
            return *this;
        }

        template<typename T>
        bool updateNode(const std::string& name, const T& nd){

            bool ok = false;
            if (net_)
                ok = snSetParamNode(net_, name.c_str(), nd.getParamsJn());
            ....
```

#### Monitoring gradients and weights

You can specify your own callback function, and insert your 'UserLayer' node after the node of interest.

```cpp
       bool addUserCBack(const std::string& name, snUserCBack cback, snUData udata){

            if (net_)
                snAddUserCallBack(net_, name.c_str(), cback, udata);
            else
                ucb_.push_back(uCBack{ name, cback, udata });
        }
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

