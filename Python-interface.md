The interface is available [here](https://github.com/Tyill/skynet/tree/master/python/libskynet).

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
 * [Activation](#activation)
 * [BatchNorm](#batchnorm)
 * [UserLayer](#userlayer)

Examples of use 
 * [MNIST](#mnist)
 * [CIFAR-10](#cifar-10)
 * [UNET-tiny](#unet-tiny)
 * [ResNet50](#resnet50)

***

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
        """
        init
        :param jnNet: architec of net json
        :param weightPath: weight file path
        """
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
        """
        Training net - cycle fwd<->bwd with calc error
        :param lr: lerning rate
        :param inTns: in tensor NCHW(bsz, ch, h, w)
        :param outTns: out tensor NCHW(bsz, ch, h, w)
        :param trgTns: target tensor
        :param outAccurate: accurate
        :return: True ok
        """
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
```python
 def getGetArchitecNet(self) -> str:
        """
        architecture of net
        :return: arch in json. '' - error
        """
```

#### Save and load weight of layer

```python
  def setWeightNode(self, nodeName: str, weight: numpy.ndarray) -> bool:
        """ 
        set weight of node ('channels first' [bsz,ch,h,w])
        :param nodeName: node name
        :param weight: set array weight NCHW(bsz, ch, h, w)
        :return: True ok
        """

  def getWeightNode(self, nodeName: str, weight: [numpy.ndarray]) -> bool:
        """
         get Weight of Node ('channels first' [bsz,ch,h,w])
        :param nodeName: node name
        :param weight: out array weight NCHW(bsz, ch, h, w) as list[0] 
        :return: True ok
        """

     def loadAllWeightFromFile(self, weightPath : str) -> bool:
        """
        load All Weight From File
        :param weightPath: weight Path file
        :return: True ok
        """

     def saveAllWeightToFile(self, weightPath: str) -> bool:
        """
        save All Weight to File
        :param weightPath: weight Path file
        :return: True ok
        """
```

#### Set and get params of layer

```python
        def addNode(self, name : str, nd : snOperator, nextNodes : str):
        """
        add Node
        :param name: name node
        :param nd: tensor node
        :param nextNodes: next nodes through a space
        :return: True ok
        """
     
     def updateNode(self, name : str, nd : snOperator) -> bool:
        """
        Update params node
        :param name: name node
        :param nd: tensor node
        :return: True ok
        """

     def getOutputNode(self, nodeName: str, output: [numpy.ndarray]) -> bool:
        """
         get Output of Node
        :param nodeName: node name
        :param output: out array NCHW(bsz, ch, h, w) as list[0]
        :return: True ok
        """
```

#### Monitoring gradients and weights

You can specify your own callback function, and insert your 'UserLayer' node after the node of interest.

```python
   def addUserCallBack(self, ucbName: str, ucb) -> bool:
        """
        User callback for 'UserCBack' layer and 'LossFunction' layer
        :param ucbName: cback name
        :param ucb: cback function
        :return: True ok

        ucb = function(None,
                       str,               # name user cback
                       str,               # name node
                       bool,              # current action forward(true) or backward(false)
                       inLayer: ndarray,  # input layer - receive from prev node
                       outLayer: [ndarray], # output layer - send to next node
                       )
        """
```

Example: 
```python
 def myLayer(ucbName: str,          # name user cback
            nodeName: str,         # name node
            isFwdBwd: bool,        # current action forward(true) or backward(false)
            inLayer: np.ndarray,   # input layer - receive from prev node
            outLayer: [np.ndarray]): # output layer - send to next node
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
    'units' : '0',                           # Number of out neurons. !Required parameter [0..)
    'active' : active.relu.value,            # Activation function type. Optional parameter
    'optimizer' : optimizer.adam.value,      # Optimizer of weights. Optional parameter
    'dropOut' : '0',                         # Random disconnection of neurons. Optional parameter [0..1.F]
    'batchNorm' : batchNormType.none.value,  # Type of batch norm. Optional parameter
    'mode' : calcMode.CPU.value,             # Сalculation mode. Optional parameter
    'gpuDeviceId' : '0',                     # GPU Id. Optional parameter
    'gpuClearMem' : '0',                     # Clear memory GPU. Optional parameter
    'freeze' :'0',                           # Do not change weights. Optional parameter
    'useBias' :'1',                          # +bias. Optional parameter
    'weightInit' : weightInit.he.value,      # Type of initialization of weights. Optional parameter
    'decayMomentDW' : '0.9',                 # Optimizer of weights moment change. Optional parameter [0..1.F]
    'decayMomentWGr' : '0.99',               # Optimizer of weights moment change of prev. Optional parameter
    'lmbRegular' : '0.001',                  # Optimizer of weights l2Norm. Optional parameter [0..1.F]
    'batchNormLr' : '0.001'                  # Learning rate for batch norm coef. Optional parameter [0..)
    }

    def __init__(self,
                 units,
                 act=active.relu,
        .... 
 }        
```
The default parameters are specified.

#### Convolution

```python
 class Convolution():
    '''Convolution layer'''

    _params = {
    'filters' : '0',                         # Number of output layers. !Required parameter [0..)
    'fWidth': '3',                           # Width of mask. Optional parameter(> 0)
    'fHeight': '3',                          # Height of mask. Optional parameter(> 0)
    'padding': '0',                          # Padding around the edges. Optional parameter
    'stride':'1',                            # Mask movement step. Optional parameter(> 0)
    'dilate': '1',                           # Expansion mask. Optional parameter(> 0)
    'active' : active.relu.value,            # Activation function type. Optional parameter
    'optimizer' : optimizer.adam.value,      # Optimizer of weights. Optional parameter
    'dropOut' : '0',                         # Random disconnection of neurons. Optional parameter [0..1.F]
    'batchNorm' : batchNormType.none.value,  # Type of batch norm. Optional parameter
    'mode' : calcMode.CPU.value,             # Сalculation mode. Optional parameter
    'gpuDeviceId' : '0',                     # GPU Id. Optional parameter
    'gpuClearMem' : '0',                     # Clear memory GPU. Optional parameter
    'freeze' :'0',                           # Do not change weights. Optional parameter
    'useBias' :'1',                          # +bias. Optional parameter
    'weightInit' : weightInit.he.value,      # Type of initialization of weights. Optional parameter
    'decayMomentDW' : '0.9',                 # Optimizer of weights moment change. Optional parameter [0..1.F]
    'decayMomentWGr' : '0.99',               # Optimizer of weights moment change of prev. Optional parameter
    'lmbRegular' : '0.001',                  # Optimizer of weights l2Norm. Optional parameter [0..1.F]
    'batchNormLr' : '0.001'                  # Learning rate for batch norm coef. Optional parameter [0..)
    }

    def __init__(self,
                 filters,
                 act=active.relu,
        ....
```
The default parameters are specified.

#### Deconvolution

```python
 class Deconvolution():
    '''Deconvolution layer'''

    _params = {
        'filters': '0',                        # Number of output layers. !Required parameter [0..)
        'fWidth': '3',                         # Width of mask. Optional parameter(> 0)
        'fHeight': '3',                        # Height of mask. Optional parameter(> 0)
        'stride': '2',                         # Mask movement step. Optional parameter(> 0)
        'active': active.relu.value,           # Activation function type. Optional parameter
        'optimizer': optimizer.adam.value,     # Optimizer of weights. Optional parameter
        'dropOut': '0',                        # Random disconnection of neurons. Optional parameter [0..1.F]
        'batchNorm': batchNormType.none.value, # Type of batch norm. Optional parameter
        'mode': calcMode.CPU.value,            # Сalculation mode. Optional parameter
        'gpuDeviceId': '0',                    # GPU Id. Optional parameter
        'gpuClearMem': '0',                    # Clear memory GPU. Optional parameter
        'freeze': '0',                         # Do not change weights. Optional parameter
        'weightInit': weightInit.he.value,     # Type of initialization of weights. Optional parameter
        'decayMomentDW': '0.9',                # Optimizer of weights moment change. Optional parameter [0..1.F]
        'decayMomentWGr': '0.99',              # Optimizer of weights moment change of prev. Optional parameter
        'lmbRegular': '0.001',                 # Optimizer of weights l2Norm. Optional parameter [0..1.F]
        'batchNormLr': '0.001'                 # Learning rate for batch norm coef. Optional parameter [0..)
    }

    def __init__(self,
                 filters,
                 act=active.relu,
        .....
```
The default parameters are specified.

#### Pooling

```python
   class Pooling():
    '''Pooling layer'''

    _params = {
        'kernel': '2',              # Square Mask Size. Optional parameter (> 0)
        'stride': '2',              # Mask movement step. Optional parameter(> 0)
        'pool': poolType.max.value, # Operator Type. Optional parameter
        'mode': calcMode.CPU.value, # Сalculation mode. Optional parameter
        'gpuDeviceId': '0',         # GPU Id. Optional parameter
        'gpuClearMem': '0',         # Clear memory GPU. Optional parameter
    }

    def __init__(self,
                 kernel = 2,
        .... 
```
The default parameters are specified.<br/> 
If the mask does not completely enter the image, the image automatically extends around the edges.

#### LossFunction

Operator for automatic error calculation.<br/>
Depending on the network task being solved, supports the following types of errors:<br/>
 * "softMaxACrossEntropy" - for multiclass classification<br/>
 * "binaryCrossEntropy" - for binary classification<br/>
 * "regressionMSE" - regression of a function with least-squares estimation<br/>
 * "userLoss" - user operator<br/>

```python
 class LossFunction():
    '''Error function calculation layer'''

    _params = {
        'loss': lossType.softMaxToCrossEntropy.value,
        'cbackName': ''    # for user cback
    }
```
#### Switch

Operator for transferring data to several nodes at once.<br/>
In the process, you can change the way out - function net.updateNode().<br/>
Data can only be received from one node.<br/>

```python
 class Switch():
  
    _params = {
        'nextWay':''       # next nodes through a space
    }

    def __init__(self, nextWay : str):
        self._params['nextWay'] = nextWay

```


Example: 

```python
    # create net
net = snNet.Net()
net.addNode('In', snOperator.Input(), 'SW') \
   .addNode('SW', snOperator.Switch(), 'FC1 FC2') \
   .addNode('FC1', snOperator.FullyConnected(256), 'Sum') \
   .addNode('FC2', snOperator.FullyConnected(256), 'Sum') \
   .addNode('Sum', snOperator.Summator(), 'LS') \
   .addNode('LS', snOperator.LossFunction(snType.lossType.softMaxToCrossEntropy), 'Output')
```

#### Lock

Operator to block further calculation at the current location.<br/>
In the process, you can change the way out - function net.updateNode().<br/>
It is designed for the ability to dynamically disconnect the parallel branches of the network during operation.

```python
  class Lock():
  
    _params = {
        'state':lockType.unlock.value   # Blocking activity. Optional parameter
    }

    def __init__(self, lock):
        self._params['state'] = lock.value
```
Example: 

```python
      # create net
net = snNet.Net()
net.addNode('In', snOperator.Input(), 'SW') \
   .addNode('SW', snOperator.Switch(), 'FC1 FC2') \
   .addNode('FC1', snOperator.FullyConnected(256), 'Sum') \
   .addNode('LC', snOperator.Lock(snType.lockType.unlock), 'Sum') \
   .addNode('FC2', snOperator.FullyConnected(256), 'Sum') \
   .addNode('Sum', snOperator.Summator(), 'LS') \
   .addNode('LS', snOperator.LossFunction(snType.lossType.softMaxToCrossEntropy), 'Output')
```

#### Summator

The operator is designed to combine the values of two layers.<br/>
The consolidation can be performed by the following options: "summ", "diff", "mean".<br/>
**The dimensions of the input layers must be the same.**

```python
class Summator():
    
    _params = {
        'type': summatorType.summ.value
    }

    def __init__(self, type : summatorType):
        self._params['type'] = type.value
```
Example: 

```python
    # create net
net = snNet.Net()
net.addNode('In', snOperator.Input(), 'SW') \
   .addNode('SW', snOperator.Switch(), 'FC1 FC2') \
   .addNode('FC1', snOperator.FullyConnected(256), 'Sum') \
   .addNode('LC', snOperator.Lock(snType.lockType.unlock), 'Sum') \
   .addNode('FC2', snOperator.FullyConnected(256), 'Sum') \
   .addNode('Sum', snOperator.Summator(), 'LS') \
   .addNode('LS', snOperator.LossFunction(snType.lossType.softMaxToCrossEntropy), 'Output')
```
#### Crop

ROI clipping in each image of each channel.<br/>

```python
 class Crop():
   
    _params = {
        'roi': '0 0 0 0'     # region of interest
    }

    def __init__(self, rct: rect):
        self._params['roi'] = rct.value()
```

#### Concat

The operator connects the channels with multiple layers.<br/>

```python
class Concat():
    
    _params = {
        'sequence': ''         # prev nodes through a space
    }
	
    def __init__(self, sequence: str):
        self._params['sequence'] = sequence
```
Example: 

```python
# create net
net = snNet.Net()
net.addNode('In', snOperator.Input(), 'C1 C2') \ 
   
   .addNode('C1', snOperator.Convolution(20), 'R1') \
   .addNode('R1', snOperator.Resize(snType.diap(0, 20), snType.diap(0, 20)), 'Conc') \

   .addNode('C2', snOperator.Convolution(20), 'R2') \
   .addNode('R2', snOperator.Resize(snType.diap(0, 20), snType.diap(20, 40)), 'Conc') \

   .addNode('Conc', snOperator.Concat('R1 R2'), 'LS') \
   .addNode('LS', snOperator.LossFunction(snType.lossType.softMaxToCrossEntropy), 'Output')
   
```


#### Resize

Change the number of channels.<br/>
Works in conjunction with "Concat".<br/>

```python
 class Resize():
   
    _params = {
        'fwdDiap': '0 0',     # diap layer through a space
        'bwdDiap': '0 0'
    }

    def __init__(self, fwdDiap: diap, bwdDiap: diap):
        self._params['fwdDiap'] = fwdDiap.value()
        self._params['bwdDiap'] = bwdDiap.value()
```
Example: 

```python
     # create net
     net = snNet.Net()
     net.addNode('In', snOperator.Input(), 'C1 C2')

        .addNode('C1', snOperator.Convolution(20, snType.calcMode::CPU), 'R1')
        .addNode('R1', snOperator.Resize(snType.diap(0 20), snType.diap(0 20), 'Conc')

        .addNode('C2', snOperator.Convolution(20, snType.calcMode.CPU), 'R2')
        .addNode('R2', snOperator.Resize(snType.diap(0 20), snType.diap(20 40)), 'Conc')

        .addNode('Conc', snOperator.Concat('R1 R2'), 'LS')
        .addNode('LS', snOperator.LossFunction(snType.lossType.softMaxToCrossEntropy), 'Output');
```


#### Activation

Activation function operator.<br/>

```python
 
class Activation():
    '''
    The operator is activation function type.
    '''

    _params = {
        'active': active.relu.value
    }

    def __init__(self, act=active.relu):
        self._params['active'] = act.value
```

#### BatchNorm

```python
class BatchNormLayer():
    '''
    Batch norm
    '''

    _params = {
        'bnType': batchNormType.byChannels.value,  # Type of batch norm. Optional parameter
    }
```

#### UserLayer

Custom layer.<br/>
CallBack is set by the user, the 'net.addUserCBack' function

```python
 class UserLayer():
    
    _params = {
        'cbackName': ''
    }

    def __init__(self, cbackName: str):
        self._params['cbackName'] = cbackName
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
#### MNIST
![](https://github.com/Tyill/skynet/blob/master/example/mnist/mnist.jpg)
```python

from libskynet import*
import numpy as np
import imageio
import random
import ctypes
import datetime
import os

# create net
net = snNet.Net()
net.addNode('In', snOperator.Input(), 'C1') \
   .addNode('C1', snOperator.Convolution(15, snType.calcMode.CUDA), 'C2') \
   .addNode('C2', snOperator.Convolution(25, snType.calcMode.CUDA), 'P1') \
   .addNode('P1', snOperator.Pooling(snType.calcMode.CUDA), 'F1') \
   .addNode('F1', snOperator.FullyConnected(256, snType.calcMode.CUDA), 'F2') \
   .addNode('F2', snOperator.FullyConnected(10, snType.calcMode.CUDA), 'LS') \
   .addNode('LS', snOperator.LossFunction(snType.lossType.softMaxToCrossEntropy), 'Output')

# load of weight
if (net.loadAllWeightFromFile('c:/C++/w.dat')):
    print('weight is load')
else:
    print('error load weight')

# loadImg
imgList = []
pathImg = 'c:/C++/skyNet/example/mnist/images/'
for i in range(10):
   imgList.append(os.listdir(pathImg + str(i)))

bsz = 100
lr = 0.001
accuratSumm = 0.
inLayer = np.zeros((bsz, 1, 28, 28), ctypes.c_float)
outLayer = np.zeros((bsz, 1, 1, 10), ctypes.c_float)
targLayer = np.zeros((bsz, 1, 1, 10), ctypes.c_float)

# cycle lern
for n in range(1000):

    targLayer[...] = 0

    for i in range(bsz):
        ndir = random.randint(0, 10 - 1)
        nimg = random.randint(0, len(imgList[ndir]) - 1)
        inLayer[i][0] = imageio.imread(pathImg + str(ndir) + '/' + imgList[ndir][nimg])

        targLayer[i][0][0][ndir] = 1.

    acc = [0]  # do not use default accurate
    net.training(lr, inLayer, outLayer, targLayer, acc)

    # calc accurate
    acc[0] = 0
    for i in range(bsz):
        if (np.argmax(outLayer[i][0][0]) == np.argmax(targLayer[i][0][0])):
            acc[0] += 1

    accuratSumm += acc[0]/bsz

    print(datetime.datetime.now().strftime('%H:%M:%S'), n, "accurate", accuratSumm / (n + 1))

# save weight
if (net.saveAllWeightToFile('c:/C++/w.dat')):
    print('weight is save')
else:
    print('error save weight')

```

#### CIFAR-10
![](https://github.com/Tyill/skynet/blob/master/example/cifar10/cifar10.png)
```python
from libskynet import*
import numpy as np
import imageio
import random
import ctypes
import datetime
import os

# create net
net = snNet.Net()
net.addNode('In', snOperator.Input(), 'C1') \
   .addNode('C1', snOperator.Convolution(15, -1, snType.calcMode.CUDA, snType.batchNormType.beforeActive), 'C2') \
   .addNode('C2', snOperator.Convolution(15, 0, snType.calcMode.CUDA, snType.batchNormType.beforeActive), 'P1') \
   .addNode('P1', snOperator.Pooling(snType.calcMode.CUDA), 'C3') \
   .addNode('C3', snOperator.Convolution(25, -1, snType.calcMode.CUDA, snType.batchNormType.beforeActive), 'C4') \
   .addNode('C4', snOperator.Convolution(25, 0, snType.calcMode.CUDA, snType.batchNormType.beforeActive), 'P2') \
   .addNode('P2', snOperator.Pooling(snType.calcMode.CUDA), 'C5') \
   .addNode('C5', snOperator.Convolution(40, -1, snType.calcMode.CUDA, snType.batchNormType.beforeActive), 'C6') \
   .addNode('C6', snOperator.Convolution(40, 0, snType.calcMode.CUDA, snType.batchNormType.beforeActive), 'P3') \
   .addNode('P3', snOperator.Pooling(snType.calcMode.CUDA), 'F1') \
   .addNode('F1', snOperator.FullyConnected(2048, snType.calcMode.CUDA, snType.batchNormType.beforeActive), 'F2') \
   .addNode('F2', snOperator.FullyConnected(128, snType.calcMode.CUDA, snType.batchNormType.beforeActive), 'F3') \
   .addNode('F3', snOperator.FullyConnected(10, snType.calcMode.CUDA), 'LS') \
   .addNode('LS', snOperator.LossFunction(snType.lossType.softMaxToCrossEntropy), 'Output')

# loadImg
imgList = []
pathImg = 'c:/C++/skyNet/example/cifar10/images/'
for i in range(10):
   imgList.append(os.listdir(pathImg + str(i)))

bsz = 100
lr = 0.001
accuratSumm = 0.
inLayer = np.zeros((bsz, 3, 32, 32), ctypes.c_float)
outLayer = np.zeros((bsz, 1, 1, 10), ctypes.c_float)
targLayer = np.zeros((bsz, 1, 1, 10), ctypes.c_float)

# cycle lern
for n in range(1000):

    targLayer[...] = 0

    for i in range(bsz):
        ndir = random.randint(0, 10 - 1)
        nimg = random.randint(0, len(imgList[ndir]) - 1)
        inLayer[i] = imageio.imread(pathImg + str(ndir) + '/' + imgList[ndir][nimg]).reshape(3,32,32)

        targLayer[i][0][0][ndir] = 1.

    acc = [0]  # do not use default accurate
    net.training(lr, inLayer, outLayer, targLayer, acc)

    # calc accurate
    acc[0] = 0
    for i in range(bsz):
        if (np.argmax(outLayer[i][0][0]) == np.argmax(targLayer[i][0][0])):
            acc[0] += 1

    accuratSumm += acc[0]/bsz

    print(datetime.datetime.now().strftime('%H:%M:%S'), n, "accurate", accuratSumm / (n + 1))
```

#### UNET-tiny
![](https://github.com/Tyill/skynet/blob/master/example/unet/unet.png)
```python
from libskynet import*
import numpy as np
import imageio
import random
import ctypes
import datetime
import os


# create net
net = snNet.Net()
net.addNode("In", snOperator.Input(), "C1") \
   .addNode("C1", snOperator.Convolution(10, -1, snType.calcMode.CUDA), "C2") \
   .addNode("C2",snOperator.Convolution(10, 0, snType.calcMode.CUDA), "P1 Crop1") \
   .addNode("Crop1", snOperator.Crop(snType.rect(0, 0, 487, 487)), "Rsz1") \
   .addNode("Rsz1", snOperator.Resize(snType.diap(0, 10), snType.diap(0, 10)), "Conc1") \
   .addNode("P1", snOperator.Pooling(snType.calcMode.CUDA), "C3") \
   \
   .addNode("C3", snOperator.Convolution(10, -1, snType.calcMode.CUDA), "C4") \
   .addNode("C4", snOperator.Convolution(10, 0, snType.calcMode.CUDA), "P2 Crop2") \
   .addNode("Crop2", snOperator.Crop(snType.rect(0, 0, 247, 247)), "Rsz2") \
   .addNode("Rsz2", snOperator.Resize(snType.diap(0, 10), snType.diap(0, 10)), "Conc2") \
   .addNode("P2", snOperator.Pooling(snType.calcMode.CUDA), "C5") \
   \
   .addNode("C5", snOperator.Convolution(10, 0, snType.calcMode.CUDA), "C6") \
   .addNode("C6", snOperator.Convolution(10, 0, snType.calcMode.CUDA), "DC1") \
   .addNode("DC1", snOperator.Deconvolution(10, snType.calcMode.CUDA), "Rsz3") \
   .addNode("Rsz3", snOperator.Resize(snType.diap(0, 10), snType.diap(10, 20)), "Conc2") \
   \
   .addNode("Conc2", snOperator.Concat("Rsz2 Rsz3"), "C7") \
   \
   .addNode("C7", snOperator.Convolution(10, 0, snType.calcMode.CUDA), "C8") \
   .addNode("C8", snOperator.Convolution(10, 0, snType.calcMode.CUDA), "DC2") \
   .addNode("DC2", snOperator.Deconvolution(10, snType.calcMode.CUDA), "Rsz4") \
   .addNode("Rsz4", snOperator.Resize(snType.diap(0, 10), snType.diap(10, 20)), "Conc1") \
   \
   .addNode("Conc1", snOperator.Concat("Rsz1 Rsz4"), "C9") \
   \
   .addNode("C9", snOperator.Convolution(10, 0, snType.calcMode.CUDA), "C10")

convOut = snOperator.Convolution(1, 0, snType.calcMode.CUDA)
convOut.act = snType.active.sigmoid;
net.addNode("C10", convOut, "LS") \
   .addNode('LS', snOperator.LossFunction(snType.lossType.binaryCrossEntropy), 'Output')

# loadImg

pathImg = 'c:/C++/skyNet/example/unet/images/'
imgList = os.listdir(pathImg)

pathLabel= 'c:/C++/skyNet/example/unet/labels/'
labelsList = os.listdir(pathLabel)

bsz = 5
lr = 0.001
accuratSumm = 0.
inLayer = np.zeros((bsz, 1, 512, 512), ctypes.c_float)
outLayer = np.zeros((bsz, 1, 483, 483), ctypes.c_float)
targLayer = np.zeros((bsz, 1, 483, 483), ctypes.c_float)

# cycle lern
for n in range(1000):

    targLayer[...] = 0

    for i in range(bsz):
        nimg = random.randint(0, len(imgList) - 1)
        inLayer[i] = imageio.imread(pathImg + imgList[nimg])

        targLayer[i] = np.resize(imageio.imread(pathLabel + labelsList[nimg]), (1, 483, 483)) / 255.

    acc = [0]  # do not use default accurate
    net.training(lr, inLayer, outLayer, targLayer, acc)

    accuratSumm += acc[0]

    print(datetime.datetime.now().strftime('%H:%M:%S'), n, "accurate", accuratSumm / (n + 1))

```

#### ResNet50
![](https://github.com/Tyill/skynet/blob/master/example/resnet50/resnet.png)
```python


from libskynet import*
import numpy as np
from keras.preprocessing import image
from keras.applications.resnet50 import preprocess_input

def idntBlock(net,
              kernelSize,
              filters,
              oprName,
              nextOprName):
    """The identity block is the block that has no conv layer at shortcut.

    # Arguments
        kernelSize: default 3, the kernel size of middle conv layer at main path
        filters: list of integers, the filters of 3 conv layer at main path

    # Returns
        Output tensor for the block.
    """

    net.addNode(oprName + '2a', snOperator.Convolution(filters[0],
                                                       (1, 1),
                                                       0,  # no padding
                                                       1,
                                                       snType.batchNormType.beforeActive),
                                                       oprName + '2b') \
       .addNode(oprName + '2b', snOperator.Convolution(filters[1],
                                                       kernelSize,
                                                       -1,  # same padding
                                                       1,
                                                       snType.batchNormType.beforeActive),
                                                       oprName + '2c') \
       .addNode(oprName + '2c', snOperator.Convolution(filters[2],
                                                       (1, 1),
                                                       0,  # no padding
                                                       1,
                                                       snType.batchNormType.beforeActive,
                                                       snType.active.none),
                                                       oprName + 'Sum') \
    # summator
    net.addNode(oprName + 'Sum', snOperator.Summator(snType.summatorType.summ), oprName + 'Act') \
       .addNode(oprName + 'Act', snOperator.Activation(snType.active.relu), nextOprName)


def convBlock(net,
               kernelSize,
               filters,
               stride,
               oprName,
               nextOprName):
    """A block that has a conv layer at shortcut.

    # Arguments
        kernel_size: default 3, the kernel size of middle conv layer at main path
        filters: list of integers, the filters of 3 conv layer at main path
        strides: Strides for the first conv layer in the block.

    # Returns
        Output tensor for the block.
    """

    net.addNode(oprName + '2a', snOperator.Convolution(filters[0],
                                                       (1, 1),
                                                       0,  # no padding
                                                       stride,
                                                       snType.batchNormType.beforeActive),
                                                       oprName + '2b') \
       .addNode(oprName + '2b', snOperator.Convolution(filters[1],
                                                       kernelSize,
                                                       -1,  # same padding
                                                       1,
                                                       snType.batchNormType.beforeActive),
                                                       oprName + '2c') \
       .addNode(oprName + '2c', snOperator.Convolution(filters[2],
                                                       (1, 1),
                                                       0,  # no padding
                                                       1,
                                                       snType.batchNormType.beforeActive,
                                                       snType.active.none),
                                                       oprName + 'Sum') \
    # shortcut
    net.addNode(oprName + '1', snOperator.Convolution(filters[2],
                                                      (1, 1),
                                                      0,      # no padding
                                                      stride,
                                                      snType.batchNormType.beforeActive,
                                                      snType.active.none),
                                                      oprName + 'Sum') \
    # summator
    net.addNode(oprName + 'Sum', snOperator.Summator(snType.summatorType.summ), oprName + 'Act') \
       .addNode(oprName + 'Act', snOperator.Activation(snType.active.relu), nextOprName)


### Create net
net = snNet.Net()

net.addNode('In', snOperator.Input(), 'conv1') \
   .addNode('conv1', snOperator.Convolution(64, (7, 7), 3, 2, snType.batchNormType.beforeActive, snType.active.none), 'pool1_pad') \
   .addNode('pool1_pad', snOperator.Pooling(3, 2), 'res2a_branch1 res2a_branch2a')

convBlock(net, (3, 3), filters=[64, 64, 256], stride=1, oprName='res2a_branch', nextOprName='res2b_branch2a res2b_branchSum')
idntBlock(net, (3, 3), filters=[64, 64, 256], oprName='res2b_branch', nextOprName='res2c_branch2a res2c_branchSum')
idntBlock(net, (3, 3), filters=[64, 64, 256], oprName='res2c_branch', nextOprName='res3a_branch1 res3a_branch2a')

convBlock(net, (3, 3), filters=[128, 128, 512], stride=2, oprName='res3a_branch', nextOprName='res3b_branch2a res3b_branchSum')
idntBlock(net, (3, 3), filters=[128, 128, 512], oprName='res3b_branch', nextOprName='res3c_branch2a res3c_branchSum')
idntBlock(net, (3, 3), filters=[128, 128, 512], oprName='res3c_branch', nextOprName='res3d_branch2a res3d_branchSum')
idntBlock(net, (3, 3), filters=[128, 128, 512], oprName='res3d_branch', nextOprName='res4a_branch1 res4a_branch2a')

convBlock(net, (3, 3), filters=[256, 256, 1024], stride=2, oprName='res4a_branch', nextOprName='res4b_branch2a res4b_branchSum')
idntBlock(net, (3, 3), filters=[256, 256, 1024], oprName='res4b_branch', nextOprName='res4c_branch2a res4c_branchSum')
idntBlock(net, (3, 3), filters=[256, 256, 1024], oprName='res4c_branch', nextOprName='res4d_branch2a res4d_branchSum')
idntBlock(net, (3, 3), filters=[256, 256, 1024], oprName='res4d_branch', nextOprName='res4e_branch2a res4e_branchSum')
idntBlock(net, (3, 3), filters=[256, 256, 1024], oprName='res4e_branch', nextOprName='res4f_branch2a res4f_branchSum')
idntBlock(net, (3, 3), filters=[256, 256, 1024], oprName='res4f_branch', nextOprName='res5a_branch1 res5a_branch2a')

convBlock(net, (3, 3), filters=[512, 512, 2048], stride=2, oprName='res5a_branch', nextOprName='res5b_branch2a res5b_branchSum')
idntBlock(net, (3, 3), filters=[512, 512, 2048], oprName='res5b_branch', nextOprName='res5c_branch2a res5c_branchSum')
idntBlock(net, (3, 3), filters=[512, 512, 2048], oprName='res5c_branch', nextOprName='avg_pool')

net.addNode('avg_pool', snOperator.Pooling(7, 7, snType.poolType.avg), 'fc1000') \
   .addNode('fc1000', snOperator.FullyConnected(1000, snType.active.none), 'LS') \
   .addNode('LS', snOperator.LossFunction(snType.lossType.softMaxToCrossEntropy), 'Output')

#################################


### Set weight

weightTF = snWeight.loadHdf5Group('c:\\Users\\Alex\\.keras\\models\\resnet50_weights_tf_dim_ordering_tf_kernels.h5')

def setWeightNd(net, nm: str, w: np.ndarray, b: np.ndarray):
    if (w.ndim == 4):
        w = np.moveaxis(w, -1, 0)
        w = np.moveaxis(w, -1, 1).copy()
        w = w.reshape((w.shape[1] * w.shape[2] * w.shape[3], w.shape[0]))

        wb = np.vstack((w, b))
        wb.resize((1, 1, wb.shape[0], wb.shape[1]))

        ok = net.setWeightNode(nm, wb)

    else:  # ndim == 2
        wb = np.vstack((w, b)).copy()
        wb.resize((1, 1, wb.shape[0], wb.shape[1]))
        ok = net.setWeightNode(nm, wb)

    return ok

def setBNormNd(net, nm: str, bn: [], outSz: ()):
   # gamma, betta, mean, varce

   tmp = np.zeros((bn[0].shape[0], outSz[0], outSz[1]), np.float32)

   newBn = np.zeros((4, bn[0].shape[0], outSz[0], outSz[1]), np.float32)

   bn[3] = (bn[3] + 0.001) ** 0.5

   for j in range(4):
      for i in range(bn[0].shape[0]):
         tmp[i] = np.full((outSz[0], outSz[1]), bn[j][i])
      newBn[j] = tmp

   ok = net.setBNornNode(nm, (newBn[0], newBn[1], newBn[2], newBn[3]))

   return ok

def setConvWeight(net, wName, bnName, weight, outSz : (), isIdnt = True):
    wnm = wName + '2a'
    bnm = bnName + '2a'
    setWeightNd(net, wnm, weight[wnm][0], weight[wnm][1])
    setBNormNd(net, wnm, weight[bnm], outSz)

    wnm = wName + '2b'
    bnm = bnName + '2b'
    setWeightNd(net, wnm, weight[wnm][0], weight[wnm][1])
    setBNormNd(net, wnm, weight[bnm], outSz)

    wnm = wName + '2c'
    bnm = bnName + '2c'
    setWeightNd(net, wnm, weight[wnm][0], weight[wnm][1])
    setBNormNd(net, wnm, weight[bnm], outSz)

    if (not isIdnt):
       wnm = wName + '1'
       bnm = bnName + '1'
       setWeightNd(net, wnm, weight[wnm][0], weight[wnm][1])
       setBNormNd(net, wnm, weight[bnm], outSz)

    return


setWeightNd(net, 'conv1', weightTF['conv1'][0], weightTF['conv1'][1])
setBNormNd(net, 'conv1', weightTF['bn_conv1'], (112, 112))

setConvWeight(net, 'res2a_branch', 'bn2a_branch', weightTF, (56, 56), False)
setConvWeight(net, 'res2b_branch', 'bn2b_branch', weightTF, (56, 56), True)
setConvWeight(net, 'res2c_branch', 'bn2c_branch', weightTF, (56, 56), True)

setConvWeight(net, 'res3a_branch', 'bn3a_branch', weightTF, (28, 28), False)
setConvWeight(net, 'res3b_branch', 'bn3b_branch', weightTF, (28, 28), True)
setConvWeight(net, 'res3c_branch', 'bn3c_branch', weightTF, (28, 28), True)
setConvWeight(net, 'res3d_branch', 'bn3d_branch', weightTF, (28, 28), True)

setConvWeight(net, 'res4a_branch', 'bn4a_branch', weightTF, (14, 14), False)
setConvWeight(net, 'res4b_branch', 'bn4b_branch', weightTF, (14, 14), True)
setConvWeight(net, 'res4c_branch', 'bn4c_branch', weightTF, (14, 14), True)
setConvWeight(net, 'res4d_branch', 'bn4d_branch', weightTF, (14, 14), True)
setConvWeight(net, 'res4e_branch', 'bn4e_branch', weightTF, (14, 14), True)
setConvWeight(net, 'res4f_branch', 'bn4f_branch', weightTF, (14, 14), True)

setConvWeight(net, 'res5a_branch', 'bn5a_branch', weightTF, (7, 7), False)
setConvWeight(net, 'res5b_branch', 'bn5b_branch', weightTF, (7, 7), True)
setConvWeight(net, 'res5c_branch', 'bn5c_branch', weightTF, (7, 7), True)

setWeightNd(net, 'fc1000', weightTF['fc1000'][0], weightTF['fc1000'][1])

#################################

img_path = 'c:\\cpp\\skyNet\\example\\resnet50\\images\\elephant.jpg'
img = image.load_img(img_path, target_size=(224, 224))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = preprocess_input(x) # (224,224,3)

x = np.moveaxis(x, -1, 1)

outAr = np.zeros((1, 1, 1, 1000), ctypes.c_float)

net.forward(False, x.copy(), outAr)

mx = np.argmax(outAr[0])

print('Predicted:', mx, 'val', outAr[0][0][0][mx])

for j in range(1000):
    print(j, ' val ', outAr[0][0][0][j])

#################################

# Compare with TF
#from keras.applications.resnet50 import ResNet50
#from keras.applications.resnet50 import preprocess_input, decode_predictions
#
#model = ResNet50(weights='imagenet')
#
#
# img = image.load_img(img_path, target_size=(224, 224))
#x = image.img_to_array(img)
#x = np.expand_dims(x, axis=0)
#x = preprocess_input(x)
#
#preds = model.predict(x)
#decode the results into a list of tuples (class, description, probability)
#(one such list for each sample in the batch)

#mx = np.argmax(preds[0])

#print('Predicted:', mx, 'val', preds[0][mx])

#print('Predicted:', decode_predictions(preds, top=3)[0])
#Predicted: [(u'n02504013', u'Indian_elephant', 0.82658225), (u'n01871265', u'tusker', 0.1122357), (u'n02504458', u'African_elephant', 0.061040461)]

#for j in range(1000):
#    print(j, ' val ', preds[0][j])

```
