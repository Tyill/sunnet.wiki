The interface is available here: https://github.com/Tyill/skynet/tree/master/python/libskynet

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

```python
 class Net():
    """Net object."""

    _net = 0
    _nodes = []
    _errCBack = 0
    _userCBack = {}

    def __init__(self, jnNet : str = '', weightPath : str = ''):

        if (len(jnNet) > 0):
            self._createNetJn(jnNet)

        if (self._net and (len(weightPath) > 0)):
            self.loadAllWeightFromFile(weightPath)

```

Example: 
```python
    # create net
net = snNet.Net()
net.addNode('In', snOperator.Input(), 'C1') \
   .addNode('C1', snOperator.Convolution(15), 'C2') \
   .addNode('C2', snOperator.Convolution(25), 'P1') \
   .addNode('P1', snOperator.Pooling(), 'F1') \
   .addNode('F1', snOperator.FullyConnected(256), 'UCB') \
   .addNode('UCB', snOperator.UserLayer('myLayer'), 'F2') \
   .addNode('F2', snOperator.FullyConnected(10), 'LS') \
   .addNode('LS', snOperator.LossFunction(snType.lossType.softMaxToCrossEntropy), 'Output')
```

#### Training net

You can train a network in two ways:
* by calling one function 'snTraining'
* and by the standard way: forwarding the function 'snForward', calculating your own error, passing back the function 'snBackward'.

Let's see the first option.
```python
        def training(self, lr: float, inTns: numpy.ndarray, outTns: numpy.ndarray,
                 trgTns: numpy.ndarray, outAccurate : []) -> bool:
        """Training net - cycle fwd<->bwd with calc error."""
```
Example: 
```python
        # cycle lern
accuratSumm = 0.;
for n in range(1000):

    targLayer[...] = 0

    for i in range(bsz):
        ndir = random.randint(0, 10 - 1)
        nimg = random.randint(0, len(imgList[ndir]) - 1)
        inLayer[i][0] = imageio.imread(pathImg + str(ndir) + '/' + imgList[ndir][nimg])

        targLayer[i][0][0][ndir] = 1.

    acc = [0]
    net.training(0.001, inLayer, outLayer, targLayer, acc)

    accuratSumm += acc[0]

    print(n, "accurate", accuratSumm / (n + 1))
```
The function takes a batch of input data and the target result.<br/>
Returns the result and the evaluation by a batch.

#### Save and load weight of layer

```python
 def setWeightNode(self, nodeName: str, weight: numpy.ndarray) -> bool:
        """ setWeightNode """

 def getWeightNode(self, nodeName: str, weight: [numpy.ndarray]) -> bool:
        """ getWeightNode """

 def loadAllWeightFromFile(self, weightPath : str) -> bool:
        """load All Weight From File"""

 def saveAllWeightToFile(self, weightPath: str) -> bool:
        """save All Weight to File"""
```

#### Set and get params of layer

```python
    def addNode(self, name : str, nd : snOperator, nextNodes : str):
        """Add node."""
     
    def updateNode(self, name : str, nd : snOperator) -> bool:
        """Update params node."""
```

#### Monitoring gradients and weights

You can specify your own callback function, and insert your 'UserLayer' node after the node of interest.

```python
        def addUserCallBack(self, ucbName: str, ucb) -> bool:
        """
        User callback for 'UserCBack' layer and 'LossFunction' layer

        ucb = function(None,
                       str,               # name user cback
                       str,               # name node
                       bool,              # current action forward(true) or backward(false)
                       inLayer: ndarray,  # input layer - receive from prev node
                       outLayer: ndarray, # output layer - send to next node
                       )
        """
```

Example: 
```python
    def myLayer(ucbName: str,          # name user cback
            nodeName: str,         # name node
            isFwdBwd: bool,        # current action forward(true) or backward(false)
            inLayer: np.ndarray,   # input layer - receive from prev node
            outLayer: np.ndarray): # output layer - send to next node
   pass

# create net
net = snNet.Net()
net.addNode('In', snOperator.Input(), 'C1') \
   .addNode('C1', snOperator.Convolution(15), 'C2') \
   .addNode('C2', snOperator.Convolution(25), 'P1') \
   .addNode('P1', snOperator.Pooling(), 'F1') \
   .addNode('F1', snOperator.FullyConnected(256), 'UCB') \
   .addNode('UCB', snOperator.UserLayer('myLayer'), 'F2') \
   .addNode('F2', snOperator.FullyConnected(10), 'LS') \
   .addNode('LS', snOperator.LossFunction(snType.lossType.softMaxToCrossEntropy), 'Output')

# user cback
net.addUserCallBack('myLayer', myLayer)
```

#### Input
The input node receives the user data, and transmits further along the chain.<br/>

```python
  
    net = snNet.Net()
    net.addNode('In', snOperator.Input(), 'C1') \
    ....    
```

#### Output

The interface is not implemented as unnecessary.<br/>
For the last node, the next one is set as "Output".

Example: 
```python
    net = snNet.Net()
net.addNode('In', snOperator.Input(), 'C1') \
   .addNode('C1', snOperator.Convolution(15), 'C2') \
   .
   .
   .addNode('LS', snOperator.LossFunction(snType.lossType.softMaxToCrossEntropy), 'Output')
```

#### FullyConnected

```python
   
    class FullyConnected():
    '''Fully connected layer'''

    _params = {
    'kernel' : '0',
    'active' : active.relu.value,
    'optimizer' : optimizer.adam.value,
    'dropOut' : '0',
    'batchNorm' : batchNormType.none.value,
    'mode' : calcMode.CPU.value,
    'gpuDeviceId' : '0',
    'gpuClearMem' : '0',
    'freeze' :'0',
    'weightInit' : weightInit.he.value,
    'decayMomentDW' : '0.9',
    'decayMomentWGr' : '0.99',
    'lmbRegular' : '0.001',
    'batchNormLr' : '0.001'
    }

    def __init__(self,
                 kernel,
                 act=active.relu,
        .... 
 }        
```
The default parameters are specified.

#### Convolution

```python
   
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

```python
   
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

```python
    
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

```python
   
    class LossFunction{

    public:
           
        lossType loss;

        LossFunction(lossType loss_) : loss(loss_){};

```
#### Switch

Operator for transferring data to several nodes at once.<br/>
In the process, you can change the way out - function net.updateNode().<br/>
Data can only be received from one node.<br/>

```python
    
    class Switch{

    public:

        std::string nextWay;
       
        Switch(const std::string& nextWay_) :nextWay(nextWay_){};

```


Example: 

```python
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

```python
   
    class Lock{

    public:
             
        lockType lockTp;    ///< Blocking activity. Optional parameter

        Lock(lockType lockTp_) : lockTp(lockTp_){} 
```
Example: 

```python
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

```python

    class Summator{

    public:
         
        summatorType summType;

        Summator(summatorType summType_ = summatorType::summ) : summType(summType_){};
```
Example: 

```python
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

```python
 class Crop{

    public:
        
        rect rct;

        Crop(const rect& rct_) : rct(rct_){};
```

#### Concat

The operator connects the channels with multiple layers.<br/>

```python
 class Concat{

    public:
              
        std::string sequence;

        Concat(const std::string& sequence_) : sequence(sequence_){};
```
Example: 

```python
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

```python
 class Resize{

    public:
               
        diap fwdDiap, bwdDiap;

        Resize(const diap& fwdDiap_, const diap& bwdDiap_) :
            fwdDiap(fwdDiap_), bwdDiap(bwdDiap_){};
```
Example: 

```python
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

```python
 class UserLayer{

    public:
       
        std::string cbackName;

        UserLayer(const std::string& cbackName_) : cbackName(cbackName_){};
```

Example: 

```python
    namespace sn = SN_API;

    sn::Net snet;

    net.addUserCBack("myLayer", myLayer, 0);
    
    snet.addNode("Input", sn::Input(), "C1 C2")
        .addNode("C1", sn::Convolution(20, sn::calcMode::CPU), "UL")
        .addNode("UL", sn::UserLayer("myLayer"), "C2")
        .addNode("C2", sn::Convolution(20, sn::calcMode::CPU), "LS")
        .addNode("LS", sn::LossFunction(sn::lossType::softMaxToCrossEntropy), "Output");
```

