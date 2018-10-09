The interface is available here: https://github.com/Tyill/skynet/tree/master/cpp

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
 * [CIFAR-10](#cifar-10)
 * [UNET](#unet)

***

#### Create net

Creating a Network Architecture

```cpp
        /// create net
        /// @param[in] jnNet - network architecture in JSON
        /// @param[in] weightPath - path to file with weight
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
         /// training action - cycle forward-backward
        /// @param[in] lr - lerning rate
        /// @param[in] inTns - in tensor
        /// @param[inout] outTns - out tensor
        /// @param[in] targetTns - target tensor
        /// @param[inout] outAccurate - accurate error
        /// @return true - ok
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
        /// architecture of net in json
        /// @return jn arch
        std::string getArchitecNetJN(){

            if (!net_ && !createNet()) return "";

            char* arch = nullptr;
            snGetArchitecNet(net_, &arch);
            
            std::string ret = arch;

            snFreeResources(0, arch);

            return ret;
        }
```

#### Save and load weight of layer

```cpp
        /// save all weight's in file
        /// @param[in] path - file path
        /// @return true - ok
        bool saveAllWeightToFile(const std::string& path){

            if (!net_) return false;

            return snSaveAllWeightToFile(net_, path.c_str());
        }

        /// load all weight's from file
        /// @param[in] path - file path
        /// @return true - ok
        bool loadAllWeightFromFile(const std::string& path){

            if (!net_ && !createNet()) return false;

            return snLoadAllWeightFromFile(net_, path.c_str());
        }
```

#### Set and get params of layer

```cpp
        /// add node (layer)
        /// @param[in] name - name node in architecture of net
        /// @param[in] nd - tensor node
        /// @param[in] nextNodes - next nodes through a space
        /// @return ref Net
        template<typename T> 
        Net& addNode(const std::string& name, T& nd, const std::string& nextNodes){
                        
            nodes_.push_back(node{ name, nd.name(), nd.getParamsJn(), nextNodes });
            
            return *this;
        }

        /// update param node (layer)
        /// @param[in] name - name node in architecture of net
        /// @param[in] nd - tensor node
        /// @return true - ok
        template<typename T>
        bool updateNode(const std::string& name, const T& nd){

            bool ok = false;
            if (net_)
                ok = snSetParamNode(net_, name.c_str(), nd.getParamsJn());
        .......

        /// get output of node
        /// @param[in] name - name node in architecture of net
        /// @param[out] output - output tensor
        /// @return true - ok
        bool getOutputNode(const std::string& name, Tensor& output){

            if (!net_) return false;
        .......
         
```

#### Monitoring gradients and weights

You can specify your own callback function, and insert your 'UserLayer' node after the node of interest.

```cpp
        /// add user callback
        /// @param[in] name - name userCBack in architecture of net
        /// @param[in] cback - call back function
        /// @param[in] udata - aux data
        /// @return true - ok
        bool addUserCBack(const std::string& name, snUserCBack cback, snUData udata){

            if (net_)
                snAddUserCallBack(net_, name.c_str(), cback, udata);
            else
                ucb_.push_back(uCBack{ name, cback, udata });
        }
```

#### Input
The input node receives the user data, and transmits further along the chain.<br/>

```cpp
  namespace sn = SN_API;

    sn::Net snet;
    
    snet.addNode("Input", sn::Input(), "FC2")
  ....    
```

#### Output

The interface is not implemented as unnecessary.<br/>
For the last node, the next one is set as "Output".

Example: 
```cpp
    namespace sn = SN_API;

    sn::Net snet;
    
    snet.addNode("Input", sn::Input(), "FC1")
        .addNode("FC1", sn::FullyConnected(125, sn::calcMode::CPU), "FC2")
        .
        .
        .addNode("LS", sn::LossFunction(sn::lossType::softMaxToCrossEntropy), "Output");
```

#### FullyConnected

```cpp     
   
    class FullyConnected{

    public:

        uint32_t kernel;                           ///< Number of hidden neurons. !Required parameter [0..)
        active act = active::relu;                 ///< Activation function type. Optional parameter
        optimizer opt = optimizer::adam;           ///< Optimizer of weights. Optional parameter
        snFloat dropOut = 0.0;                     ///< Random disconnection of neurons. Optional parameter [0..1.F]
        batchNormType bnorm = batchNormType::none; ///< Type of batch norm. Optional parameter
        calcMode mode = calcMode::CPU;             ///< Сalculation mode. Optional parameter           
        uint32_t gpuDeviceId = 0;                  ///< GPU Id
        bool gpuClearMem = false;                  ///< Clear memory GPU. Optional parameter
        bool freeze = false;                       ///< Do not change weights. Optional parameter
        weightInit wini = weightInit::he;          ///< Type of initialization of weights. Optional parameter
        snFloat decayMomentDW = 0.9;               ///< Optimizer of weights moment change. Optional parameter [0..1.F]
        snFloat decayMomentWGr = 0.99;             ///< Optimizer of weights moment change of prev. Optional parameter [0..1.F]
        snFloat lmbRegular = 0.001;                ///< Optimizer of weights l2Norm. Optional parameter [0..1.F]
        snFloat batchNormLr = 0.001;               ///< Learning rate for batch norm coef. Optional parameter [0..)
        
        FullyConnected(uint32_t kernel_,                          
                       active act_ = active::relu,                
                       optimizer opt_ = optimizer::adam,    
        .... 
 }        
```
The default parameters are specified.

#### Convolution

```cpp     
   
    class Convolution{

    public:
        
        uint32_t kernel;                           ///< Number of output layers. !Required parameter [0..)
        active act = active::relu;                 ///< Activation function type. Optional parameter
        optimizer opt = optimizer::adam;           ///< Optimizer of weights. Optional parameter
        snFloat dropOut = 0.0;                     ///< Random disconnection of neurons. Optional parameter [0..1.F]
        batchNormType bnorm = batchNormType::none; ///< Type of batch norm. Optional parameter
        uint32_t fWidth = 3;                       ///< Width of mask. Optional parameter(> 0)
        uint32_t fHeight = 3;                      ///< Height of mask. Optional parameter(> 0)
        uint32_t padding = 0;                      ///< Padding around the edges. Optional parameter
        uint32_t stride = 1;                       ///< Mask movement step. Optional parameter(> 0)
        uint32_t dilate = 1;                       ///< Expansion mask (> 0). Optional parameter(> 0)
        calcMode mode = calcMode::CPU;             ///< Сalculation mode. Optional parameter           
        uint32_t gpuDeviceId = 0;                  ///< GPU Id
        bool gpuClearMem = false;                  ///< Clear memory GPU. Optional parameter
        bool freeze = false;                       ///< Do not change weights. Optional parameter
        weightInit wini = weightInit::he;          ///< Type of initialization of weights. Optional parameter
        snFloat decayMomentDW = 0.9;               ///< Optimizer of weights moment change. Optional parameter [0..1.F]
        snFloat decayMomentWGr = 0.99;             ///< Optimizer of weights moment change of prev. Optional parameter [0..1.F]
        snFloat lmbRegular = 0.001;                ///< Optimizer of weights l2Norm. Optional parameter [0..1.F]
        snFloat batchNormLr = 0.001;               ///< Learning rate for batch norm coef. Optional parameter [0..)

        Convolution(uint32_t kernel_,              
            active act_ = active::relu,      
        ....
```
The default parameters are specified.

#### Deconvolution

```cpp     
   
    class Deconvolution{

    public:

        uint32_t kernel;                           ///< Number of output layers. !Required parameter [0..)
        active act = active::relu;                 ///< Activation function type. Optional parameter
        optimizer opt = optimizer::adam;           ///< Optimizer of weights. Optional parameter
        snFloat dropOut = 0.0;                     ///< Random disconnection of neurons. Optional parameter [0..1.F]
        batchNormType bnorm = batchNormType::none; ///< Type of batch norm. Optional parameter
        uint32_t fWidth = 3;                       ///< Width of mask. Optional parameter(> 0)
        uint32_t fHeight = 3;                      ///< Height of mask. Optional parameter(> 0)
        uint32_t stride = 2;                       ///< Mask movement step. Optional parameter(> 0)
        calcMode mode = calcMode::CPU;             ///< Сalculation mode. Optional parameter           
        uint32_t gpuDeviceId = 0;                  ///< GPU Id
        bool gpuClearMem = false;                  ///< Clear memory GPU. Optional parameter
        bool freeze = false;                       ///< Do not change weights. Optional parameter
        weightInit wini = weightInit::he;          ///< Type of initialization of weights. Optional parameter
        snFloat decayMomentDW = 0.9;               ///< Optimizer of weights moment change. Optional parameter [0..1.F]
        snFloat decayMomentWGr = 0.99;             ///< Optimizer of weights moment change of prev. Optional parameter [0..1.F]
        snFloat lmbRegular = 0.001;                ///< Optimizer of weights l2Norm. Optional parameter [0..1.F]
        snFloat batchNormLr = 0.001;               ///< Learning rate for batch norm coef. Optional parameter [0..)
        
        Deconvolution(uint32_t kernel_,
            active act_ = active::relu,
            optimizer opt_ = optimizer::adam,
        .....
```
The default parameters are specified.

#### Pooling

```cpp     
    
    class Pooling{

    public:
            
        uint32_t kernel = 2;              ///< Square Mask Size. Optional parameter (> 0) 
        poolType pool = poolType::max;    ///< Operator Type. Optional parameter 
        calcMode mode = calcMode::CPU;    ///< Сalculation mode. Optional parameter           
        uint32_t gpuDeviceId = 0;         ///< GPU Id
        bool gpuClearMem = false;         ///< Clear memory GPU. Optional parameter

        Pooling(uint32_t kernel_ = 2,
            poolType pool_ = poolType::max,
            calcMode mode_ = calcMode::CPU,
        .... 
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

```cpp     
   
    class LossFunction{

    public:
           
        lossType loss;

        LossFunction(lossType loss_) : loss(loss_){};

```
#### Switch

Operator for transferring data to several nodes at once.<br/>
In the process, you can change the way out - function net.updateNode().<br/>
Data can only be received from one node.<br/>

```cpp
    
    class Switch{

    public:

        std::string nextWay;
       
        Switch(const std::string& nextWay_) :nextWay(nextWay_){};

```


Example: 

```cpp
    namespace sn = SN_API;

    sn::Net snet;
    
    snet.addNode("Input", sn::Input(), "SW")
        .addNode("SW", sn::Switch(), "FC1 FC2")
        .addNode("FC1", sn::FullyConnected(10, sn::calcMode::CPU), "Sum")
        .addNode("FC2", sn::FullyConnected(10, sn::calcMode::CPU), "Sum")
        .addNode("Sum", sn::Summator(), "LS")
        .addNode("LS", sn::LossFunction(sn::lossType::softMaxToCrossEntropy), "Output");
```

#### Lock

Operator to block further calculation at the current location.<br/>
In the process, you can change the way out - function net.updateNode().<br/>
It is designed for the ability to dynamically disconnect the parallel branches of the network during operation.

```cpp     
   
    class Lock{

    public:
             
        lockType lockTp;    ///< Blocking activity. Optional parameter

        Lock(lockType lockTp_) : lockTp(lockTp_){} 
```
Example: 

```cpp
    namespace sn = SN_API;

    sn::Net snet;
    
    snet.addNode("Input", sn::Input(), "SW")
        .addNode("SW", sn::Switch(), "FC1 FC2")
        .addNode("FC1", sn::FullyConnected(10, sn::calcMode::CPU), "LC")
        .addNode("LC", sn::Lock(sn::lockType::unlock), "Sum")
        .addNode("FC2", sn::FullyConnected(10, sn::calcMode::CPU), "Sum")
        .addNode("Sum", sn::Summator(), "LS")
        .addNode("LS", sn::LossFunction(sn::lossType::softMaxToCrossEntropy), "Output");
```

#### Summator

The operator is designed to combine the values of two layers.<br/>
The consolidation can be performed by the following options: "summ", "diff", "mean".<br/>
**The dimensions of the input layers must be the same.**

```cpp    

    class Summator{

    public:
         
        summatorType summType;

        Summator(summatorType summType_ = summatorType::summ) : summType(summType_){};
```
Example: 

```cpp
namespace sn = SN_API;

    sn::Net snet;
    
    snet.addNode("Input", sn::Input(), "FC1 FC2")
        .addNode("FC1", sn::FullyConnected(10, sn::calcMode::CPU), "Sum")
        .addNode("FC2", sn::FullyConnected(10, sn::calcMode::CPU), "Sum")
        .addNode("Sum", sn::Summator(), "LS")
        .addNode("LS", sn::LossFunction(sn::lossType::softMaxToCrossEntropy), "Output");
```
#### Crop

ROI clipping in each image of each channel.<br/>

```cpp
 class Crop{

    public:
        
        rect rct;

        Crop(const rect& rct_) : rct(rct_){};
```

#### Concat

The operator connects the channels with multiple layers.<br/>

```cpp
 class Concat{

    public:
              
        std::string sequence;

        Concat(const std::string& sequence_) : sequence(sequence_){};
```
Example: 

```cpp
    namespace sn = SN_API;

    sn::Net snet;
    
    snet.addNode("Input", sn::Input(), "C1 C2")

        .addNode("C1", sn::Convolution(20, sn::calcMode::CPU), "R1")
        .addNode("R1", sn::Resize(sn::diap(0 20), sn::diap(0 20), "Conc")

        .addNode("C2", sn::Convolution(20, sn::calcMode::CPU), "R2")
        .addNode("R2", sn::Resize(sn::diap(0 20), sn::diap(20 40)), "Conc")

        .addNode("Conc", sn::Concat("R1 R2"), "LS")
        .addNode("LS", sn::LossFunction(sn::lossType::softMaxToCrossEntropy), "Output");
```


#### Resize

Change the number of channels.<br/>
Works in conjunction with "Concat".<br/>

```cpp
 class Resize{

    public:
               
        diap fwdDiap, bwdDiap;

        Resize(const diap& fwdDiap_, const diap& bwdDiap_) :
            fwdDiap(fwdDiap_), bwdDiap(bwdDiap_){};
```
Example: 

```cpp
    namespace sn = SN_API;

    sn::Net snet;
    
    snet.addNode("Input", sn::Input(), "C1 C2")

        .addNode("C1", sn::Convolution(20, sn::calcMode::CPU), "R1")
        .addNode("R1", sn::Resize(sn::diap(0 20), sn::diap(0 20), "Conc")

        .addNode("C2", sn::Convolution(20, sn::calcMode::CPU), "R2")
        .addNode("R2", sn::Resize(sn::diap(0 20), sn::diap(20 40)), "Conc")

        .addNode("Conc", sn::Concat("R1 R2"), "LS")
        .addNode("LS", sn::LossFunction(sn::lossType::softMaxToCrossEntropy), "Output");
```

#### UserLayer

Custom layer.<br/>
CallBack is set by the user, the 'net.addUserCBack' function

```cpp     
 class UserLayer{

    public:
       
        std::string cbackName;

        UserLayer(const std::string& cbackName_) : cbackName(cbackName_){};
```

Example: 

```cpp
    namespace sn = SN_API;

    sn::Net snet;

    net.addUserCBack("myLayer", myLayer, 0);
    
    snet.addNode("Input", sn::Input(), "C1 C2")
        .addNode("C1", sn::Convolution(20, sn::calcMode::CPU), "UL")
        .addNode("UL", sn::UserLayer("myLayer"), "C2")
        .addNode("C2", sn::Convolution(20, sn::calcMode::CPU), "LS")
        .addNode("LS", sn::LossFunction(sn::lossType::softMaxToCrossEntropy), "Output");
```

#### MNIST



