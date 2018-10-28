The interface is available [here](https://github.com/Tyill/skynet/tree/master/c_sharp). 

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
 * [UNET-tiny](#unet-tiny)

***

#### Create net

Creating a Network Architecture

```c_sharp
         /// <summary>
        /// create net
        /// </summary>
        /// <param name="jnNet"> network architecture in JSON </param>
        /// <param name="weightPath"> path to file with weight </param>
        public Net(string jnNet = "", string weightPath = ""){
        
            if (jnNet.Length > 0)
                createNetJN(jnNet);

            if ((net_ != null) && (weightPath.Length > 0))
                loadAllWeightFromFile(weightPath);            
        }
```

Example: 
```c_sharp
    sn.Net snet = new sn.Net();
    
    snet.addNode("Input", new sn.Input(), "C1")
                .addNode("C1", new sn.Convolution(15, 0, sn.calcMode.type.CUDA), "C2")
                .addNode("C2", new sn.Convolution(15, 0, sn.calcMode.type.CUDA), "P1")
                .addNode("P1", new sn.Pooling(sn.calcMode.type.CUDA), "FC1")
                .addNode("FC1", new sn.FullyConnected(128, sn.calcMode.type.CUDA), "FC2")
                .addNode("FC2", new sn.FullyConnected(10, sn::calcMode.type.CUDA), "LS")
                .addNode("LS", new sn.LossFunction(sn.lossType.type.softMaxToCrossEntropy), "Output");
```

#### Training net

You can train a network in two ways:
* by calling one function 'snTraining'
* and by the standard way: forwarding the function 'snForward', calculating your own error, passing back the function 'snBackward'.

Let's see the first option.
```c_sharp
          /// <summary>
        /// cycle forward-backward
        /// </summary>
        /// <param name="lr"> lerning rate</param>
        /// <param name="inTns"> in tensor</param>
        /// <param name="outTns"> out tensor</param>
        /// <param name="targetTns"> target tensor</param>
        /// <param name="outAccurate"> accurate error</param>
        /// <returns> true - ok</returns>
        public bool training(float lr, Tensor inTns, Tensor outTns, Tensor targetTns, ref float outAccurate)
        {

            if ((net_ == null) && !createNet()) return false;

            float accurate = 0;

            bool ok = snTraining(net_, lr, inTns.size(), inTns.data(), 
                outTns.size(), outTns.data(), targetTns.data(), &accurate);

            outAccurate = accurate;

            return ok;
        }
```
Example: 
```c_sharp
        // training
        float accurat = 0;
        snet.training(lr, inLayer, outLayer, targetLayer, ref accurat);

        accuratSumm += accurat;     
        Console.WriteLine(k.ToString() + " accurate " + (accuratSumm / (k + 1)).ToString() + " " +
                    snet.getLastErrorStr()); 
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
```c_sharp
        /// <summary>
        /// architecture of net in json
        /// </summary>
        /// <returns> jn arch</returns>
        public string getArchitecNetJN(){

            if ((net_ == null) && !createNet()) return "";

            char* arch = null;
            bool ok = snGetArchitecNet(net_, &arch);

            string ret = "";
            if (ok){
                ret = Marshal.PtrToStringAnsi((IntPtr)arch);

                snFreeResources(null, arch);
            }
            return ret;
        }
```

#### Save and load weight of layer

```c_sharp
        /// <summary>
        /// save all weight's in file
        /// </summary>
        /// <param name="path"> file path</param>
        /// <returns> true - ok</returns>
        public bool saveAllWeightToFile(string path)
        {

            if (net_ == null) return false;

            IntPtr cpath = Marshal.StringToHGlobalAnsi(path);

            bool ok = snSaveAllWeightToFile(net_, cpath);

            Marshal.FreeHGlobal(cpath);

            return ok;
        }

        /// <summary>
        /// load all weight's from file
        /// </summary>
        /// <param name="path">file path</param>
        /// <returns>true - ok</returns>
        public bool loadAllWeightFromFile(string path){

            if ((net_ == null) && !createNet()) return false;

            IntPtr cpath = Marshal.StringToHGlobalAnsi(path);

            bool ok = snLoadAllWeightFromFile(net_, cpath); 

            Marshal.FreeHGlobal(cpath);

            return ok;
        }
```

#### Set and get params of layer

```c_sharp
        /// <summary>
        /// add node (layer)
        /// </summary>
        /// <typeparam name="T"> operator type </typeparam>
        /// <param name="name"> name node in architecture of net</param>
        /// <param name="nd"> tensor node</param>
        /// <param name="nextNodes"> next nodes through a space</param>
        /// <returns>ref Net</returns>
        public Net addNode<T>(string name, T nd, string nextNodes){

            nodes_.Add(new node(name, ((IOperator)nd).name(), ((IOperator)nd).getParamsJn(), nextNodes));
            
            return this;
        }

        /// <summary>
        /// update param node (layer)
        /// </summary>
        /// <typeparam name="T"> operator type</typeparam>
        /// <param name="name"> name node in architecture of net</param>
        /// <param name="nd"> tensor node</param>
        /// <returns> true ok</returns>
        public bool updateNode<T>(string name, T nd)
        {

            bool ok = false;
            if (net_ != null){
            .......
        }

        /// <summary>
        /// get output of node
        /// </summary>
        /// <param name="name"> name node in architecture of net</param>
        /// <param name="output"> output tensor</param>
        /// <returns> true - ok</returns>
        public bool getOutputNode(string name, ref Tensor output)
        {

            if (net_ == null) return false;
            .......
        }          
```

#### Monitoring gradients and weights

```c_sharp
        /// <summary>
        /// get weight of node
        /// </summary>
        /// <param name="name"> name node in architecture of net</param>
        /// <param name="outWeight"> weight tensor</param>
        /// <returns> true - ok</returns>
        public bool getWeightNode(string name, ref Tensor outWeight)
        {

            if (net_ == null) return false;
            ...............
        }
```

#### Input
The input node receives the user data, and transmits further along the chain.<br/>

```c_sharp
   
    Net snet;
    
    snet.addNode("Input", new sn.Input(), "FC2")
  ....    
```

#### Output

The interface is not implemented as unnecessary.<br/>
For the last node, the next one is set as "Output".

Example: 
```c_sharp
   
    Net snet;
    
    snet.addNode("Input", new sn.Input(), "FC1")
        .addNode("FC1", new sn.FullyConnected(125, sn.calcMode.type.CPU), "FC2")
        .
        .
        .addNode("LS", sn::LossFunction(sn.lossType.type.softMaxToCrossEntropy), "Output");
```

#### FullyConnected

```c_sharp
   
    /// <summary>
    ///  Fully connected layer
    /// </summary>
    public class FullyConnected : IOperator
    {
        public uint kernel;                                        ///< Number of hidden neurons. !Required parameter [0..)
        public active act = new active(active.type.relu);          ///< Activation function type. Optional parameter
        public optimizer opt = new optimizer(optimizer.type.adam); ///< Optimizer of weights. Optional parameter
        public float dropOut = 0.0f;                               ///< Random disconnection of neurons. Optional parameter [0..1.F]
        public batchNormType bnorm = new batchNormType(batchNormType.type.none); ///< Type of batch norm. Optional parameter
        public calcMode mode = new calcMode(calcMode.type.CPU);    ///< Сalculation mode. Optional parameter           
        public uint gpuDeviceId = 0;                               ///< GPU Id. Optional parameter
        public bool gpuClearMem = false;                           ///< Clear memory GPU. Optional parameter
        public bool freeze = false;                                ///< Do not change weights. Optional parameter
        public weightInit wini = new weightInit(weightInit.type.he); ///< Type of initialization of weights. Optional parameter
        public float decayMomentDW = 0.9F;                         ///< Optimizer of weights moment change. Optional parameter [0..1.F]
        public float decayMomentWGr = 0.99F;                       ///< Optimizer of weights moment change of prev. Optional parameter [0..1.F]
        public float lmbRegular = 0.000F;                          ///< Optimizer of weights l2Norm. Optional parameter [0..1.F]
        public float batchNormLr = 0.001F;                         ///< Learning rate for batch norm coef. Optional parameter [0..)
        
        .... 
 }        
```
The default parameters are specified.

#### Convolution

```c_sharp
   
    /// <summary>
    /// Convolution layer
    /// </summary>
    public class Convolution{
                   
        public uint kernel;                           ///< Number of output layers. !Required parameter [0..)
        public active act = new active(active.type.relu);          ///< Activation function type. Optional parameter
        public optimizer opt = new optimizer(optimizer.type.adam); ///< Optimizer of weights. Optional parameter
        public float dropOut = 0.0f;                  ///< Random disconnection of neurons. Optional parameter [0..1.F]
        public batchNormType bnorm = new batchNormType(batchNormType.type.none); ///< Type of batch norm. Optional parameter
        public uint fWidth = 3;                       ///< Width of mask. Optional parameter(> 0)
        public uint fHeight = 3;                      ///< Height of mask. Optional parameter(> 0)
        public int padding = 0;                       ///< Padding around the edges. Optional parameter
        public uint stride = 1;                       ///< Mask movement step. Optional parameter(> 0)
        public uint dilate = 1;                       ///< Expansion mask. Optional parameter(> 0)
        public calcMode mode = new calcMode(calcMode.type.CPU);        ///< Сalculation mode. Optional parameter           
        public uint gpuDeviceId = 0;                  ///< GPU Id. Optional parameter
        public bool gpuClearMem = false;              ///< Clear memory GPU. Optional parameter
        public bool freeze = false;                   ///< Do not change weights. Optional parameter
        public weightInit wini = new weightInit(weightInit.type.he);   ///< Type of initialization of weights. Optional parameter
        public float decayMomentDW = 0.9F;            ///< Optimizer of weights moment change. Optional parameter [0..1.F]
        public float decayMomentWGr = 0.99F;          ///< Optimizer of weights moment change of prev. Optional parameter [0..1.F]
        public float lmbRegular = 0.001F;             ///< Optimizer of weights l2Norm. Optional parameter [0..1.F]
        public float batchNormLr = 0.001F;            ///< Learning rate for batch norm coef. Optional parameter [0..)
             
        ....
```
The default parameters are specified.

#### Deconvolution

```c_sharp
   
   /// <summary>
    /// Deconvolution layer
    /// </summary>
    public class Deconvolution
    {

        public uint kernel;                           ///< Number of output layers. !Required parameter [0..)
        public active act = new active(active.type.relu);          ///< Activation function type. Optional parameter
        public optimizer opt = new optimizer(optimizer.type.adam); ///< Optimizer of weights. Optional parameter
        public float dropOut = 0.0f;                  ///< Random disconnection of neurons. Optional parameter [0..1.F]
        public batchNormType bnorm = new batchNormType(batchNormType.type.none); ///< Type of batch norm. Optional parameter
        public uint fWidth = 3;                       ///< Width of mask. Optional parameter(> 0)
        public uint fHeight = 3;                      ///< Height of mask. Optional parameter(> 0)
        public uint stride = 1;                       ///< Mask movement step. Optional parameter(> 0)
        public calcMode mode = new calcMode(calcMode.type.CPU);        ///< Сalculation mode. Optional parameter           
        public uint gpuDeviceId = 0;                  ///< GPU Id. Optional parameter
        public bool gpuClearMem = false;              ///< Clear memory GPU. Optional parameter
        public bool freeze = false;                   ///< Do not change weights. Optional parameter
        public weightInit wini = new weightInit(weightInit.type.he);   ///< Type of initialization of weights. Optional parameter
        public float decayMomentDW = 0.9F;            ///< Optimizer of weights moment change. Optional parameter [0..1.F]
        public float decayMomentWGr = 0.99F;          ///< Optimizer of weights moment change of prev. Optional parameter [0..1.F]
        public float lmbRegular = 0.001F;             ///< Optimizer of weights l2Norm. Optional parameter [0..1.F]
        public float batchNormLr = 0.001F;            ///< Learning rate for batch norm coef. Optional parameter [0..)

        .....
```
The default parameters are specified.

#### Pooling

```c_sharp
    
    /// <summary>
    ///  Pooling layer
    /// </summary>
    public class Pooling
    {

        public uint kernel = 2;              ///< Square Mask Size. Optional parameter (> 0) 
        public pooling pool = new pooling(pooling.type.max);    ///< Operator Type. Optional parameter 
        public calcMode mode = new calcMode(calcMode.type.CPU); ///< Сalculation mode. Optional parameter           
        public uint gpuDeviceId = 0;         ///< GPU Id. Optional parameter
        public bool gpuClearMem = false;     ///< Clear memory GPU. Optional parameter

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

```c_sharp
   
    /// <summary>
    /// Error function calculation layer
    /// </summary>
    public class LossFunction{
                   
        public lossType loss;

        public LossFunction(lossType.type loss_)
        {
            loss = new lossType(loss_);
        }    
```
#### Switch

Operator for transferring data to several nodes at once.<br/>
In the process, you can change the way out - function net.updateNode().<br/>
Data can only be received from one node.<br/>

```c_sharp
    
    /// <summary>
    /// Operator for transferring data to several nodes at once.
    /// Data can only be received from one node.
    /// </summary>
    public class Switch
    {

        public string nextWay;   // next nodes through a space

        public Switch(string nextWay_)
        {
            nextWay = nextWay_;
        }
```


Example: 

```c_sharp
   
    snet.addNode("Input", new sn.Input(), "SW")
        .addNode("SW", new sn.Switch(), "FC1 FC2")
        .addNode("FC1", new sn.FullyConnected(10, sn.calcMode.type.CPU), "Sum")
        .addNode("FC2", new sn.FullyConnected(10, sn.calcMode.type.CPU), "Sum")
        .addNode("Sum", new sn.Summator(), "LS")
        .addNode("LS", new sn.LossFunction(sn.lossType.type.softMaxToCrossEntropy), "Output");
```

#### Lock

Operator to block further calculation at the current location.<br/>
In the process, you can change the way out - function net.updateNode().<br/>
It is designed for the ability to dynamically disconnect the parallel branches of the network during operation.

```c_sharp
   
    /// <summary>
    /// Operator to block further calculation at the current location.
    /// It is designed for the ability to dynamically disconnect the parallel
    /// branches of the network during operation.
    /// </summary>
    public class Lock{

        public lockType lockTp;    ///< Blocking activity. Optional parameter

        public Lock(lockType.type lockTp_)
        {
           lockTp= new lockType(lockTp_);
        }
```
Example: 

```c_sharp
       
    snet.addNode("Input", new sn.Input(), "SW")
        .addNode("SW", new sn.Switch(), "FC1 FC2")
        .addNode("FC1", new sn.FullyConnected(10, sn.calcMode.type.CPU), "LC")
        .addNode("LC", new sn.Lock(sn.lockType.unlock), "Sum")
        .addNode("FC2", new sn.FullyConnected(10, sn.calcMode.type.CPU), "Sum")
        .addNode("Sum", new sn.Summator(), "LS")
        .addNode("LS", new sn.LossFunction(sn.lossType.type.softMaxToCrossEntropy), "Output");
```

#### Summator

The operator is designed to combine the values of two layers.<br/>
The consolidation can be performed by the following options: "summ", "diff", "mean".<br/>
**The dimensions of the input layers must be the same.**

```c_sharp

    /// <summary>
    ///  The operator is designed to combine the values of two layers.
    /// The consolidation can be performed by the following options: "summ", "diff", "mean".
    /// The dimensions of the input layers must be the same.
    /// </summary>
    public class Summator{
        
        public summatorType summType;     

        public Summator(summatorType.type summType_ = summatorType.type.summ)
        {
            summType = new summatorType(summType_);
        }

```
Example: 

```c_sharp
namespace sn = SN_API;
    
    snet.addNode("Input", new sn.Input(), "FC1 FC2")
        .addNode("FC1", new sn.FullyConnected(10, sn.calcMode.type.CPU), "Sum")
        .addNode("FC2", new sn.FullyConnected(10, sn.calcMode.type.CPU), "Sum")
        .addNode("Sum", new sn.Summator(), "LS")
        .addNode("LS", new sn.LossFunction(sn.lossType.type.softMaxToCrossEntropy), "Output");
```
#### Crop

ROI clipping in each image of each channel.<br/>

```c_sharp
    /// <summary>
    /// ROI clipping in each image of each channel
    /// </summary>
    public class Crop{
                
        public rect rct;         // region of interest

        public Crop(rect rct_){
            rct = rct_;
        }

```

#### Concat

The operator connects the channels with multiple layers.<br/>

```c_sharp
    /// <summary>
    ///  The operator connects the channels with multiple layers
    /// </summary>
    public class Concat{
                      
        public string sequence;    // prev nodes through a space

        public Concat(string sequence_){
            
            sequence = sequence_;
        } 
```
Example: 

```c_sharp
   
    snet.addNode("Input", new sn.Input(), "C1 C2")

        .addNode("C1", new sn.Convolution(20, sn.calcMode.type.CPU), "R1")
        .addNode("R1", new sn.Resize(new sn.diap(0 20), new sn.diap(0 20), "Conc")

        .addNode("C2", new sn.Convolution(20, sncalcMode.type.CPU), "R2")
        .addNode("R2", new sn.Resize(new sn.diap(0 20),new sn.diap(20 40)), "Conc")

        .addNode("Conc", new sn.Concat("R1 R2"), "LS")
        .addNode("LS", new sn.LossFunction(sn.lossType.type.softMaxToCrossEntropy), "Output");
```


#### Resize

Change the number of channels.<br/>
Works in conjunction with "Concat".<br/>

```c_sharp
    /// <summary>
    ///  Change the number of channels
    /// </summary>
    public class Resize{
               
        public diap fwdDiap, bwdDiap;   // diap layer through a space

        public Resize(diap fwdDiap_, diap bwdDiap_){

            fwdDiap = fwdDiap_;
            bwdDiap = bwdDiap_;
        }
```
Example: 

```c_sharp
    namespace sn = SN_API;

    sn::Net snet;
    
    snet.addNode("Input", new sn.Input(), "C1 C2")

        .addNode("C1", new sn.Convolution(20, sn.calcMode.type.CPU), "R1")
        .addNode("R1", new sn.Resize(new sn.diap(0 20), new sn.diap(0 20), "Conc")

        .addNode("C2", new sn.Convolution(20, sn.calcMode.type.CPU), "R2")
        .addNode("R2", new sn.Resize(new sn.diap(0 20), new sn.diap(20 40)), "Conc")

        .addNode("Conc", new sn.Concat("R1 R2"), "LS")
        .addNode("LS", new sn.LossFunction(sn.lossType.type.softMaxToCrossEntropy), "Output");
```

#### UserLayer
not implemented


#### MNIST
![](https://github.com/Tyill/skynet/blob/master/example/mnist/mnist.jpg)
```c_sharp

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Runtime.InteropServices;
using System.Drawing;
using System.IO;
using sn = SN_API;

namespace Test
{
    class Program
    {
        static bool loadImage(string imgPath, uint classCnt, List<List<string>> imgName, List<int> imgCntDir)
        {           
            for (int i = 0; i < classCnt; ++i){

                string dir = imgPath + i.ToString() + "/";
                if (!Directory.Exists(dir)) continue;

                imgName.Add(new List<string>());
                string[] files = Directory.GetFiles(dir);
                foreach (string s in files)
                {
                    imgName[i].Add(s);
                }
                imgCntDir.Add(files.Count());
            }
            bool ok = imgCntDir.Count == classCnt;
            foreach (int cnt in imgCntDir)
                if (cnt == 0) ok = false;
            
            return ok;
        }

        static void Main(string[] args)
        {           
            sn.Net snet = new sn.Net();

            string ver = snet.versionLib();
            Console.WriteLine("Version snlib " + ver);

            snet.addNode("Input", new sn.Input(), "C1")
                .addNode("C1", new sn.Convolution(15, 0, sn.calcMode.type.CUDA), "C2")
                .addNode("C2", new sn.Convolution(15, 0, sn.calcMode.type.CUDA), "P1")
                .addNode("P1", new sn.Pooling(sn.calcMode.type.CUDA), "FC1")
                .addNode("FC1", new sn.FullyConnected(128, sn.calcMode.type.CUDA), "FC2")
                .addNode("FC2", new sn.FullyConnected(10, sn::calcMode.type.CUDA), "LS")
                .addNode("LS", new sn.LossFunction(sn.lossType.type.softMaxToCrossEntropy), "Output");

            string imgPath = "c://C++//skyNet//example//mnist//images//";

                      
            uint batchSz = 100, classCnt = 10, w = 28, h = 28; float lr = 0.001F;
            List<List<string>> imgName = new List<List<string>>();
            List<int> imgCntDir = new List<int>(10);
            Dictionary<string, Bitmap> images = new Dictionary<string, Bitmap>();

            if (!loadImage(imgPath, classCnt, imgName, imgCntDir))
            {
                Console.WriteLine("Error 'loadImage' path: " + imgPath);
                Console.ReadKey();
                return;
            }

            string wpath = "c:/C++/w.dat";
            if (snet.loadAllWeightFromFile(wpath))
                Console.WriteLine("Load weight ok path: " + wpath);
            else
                Console.WriteLine("Load weight err path: " + wpath);

          
            sn.Tensor inLayer = new sn.Tensor(new sn.snLSize(w, h, 1, batchSz));
            sn.Tensor targetLayer = new sn.Tensor(new sn.snLSize(classCnt, 1, 1, batchSz));
            sn.Tensor outLayer = new sn.Tensor(new sn.snLSize(classCnt, 1, 1, batchSz));
                  
            float accuratSumm = 0;
            for (int k = 0; k < 1000; ++k){

                targetLayer.reset();
                Random rnd = new Random();

                for (int i = 0; i < batchSz; ++i)
                {

                    // directory                   
                    int ndir = rnd.Next(0, (int)classCnt);
                    while (imgCntDir[ndir] == 0) ndir = rnd.Next(0, (int)classCnt);

                    // image
                    int nimg = rnd.Next(0, imgCntDir[ndir]);

                    // read
                    Bitmap img;
                    string fn = imgName[ndir][nimg];
                    if (images.ContainsKey(fn))
                        img = images[fn];
                    else
                    {
                        img = new Bitmap(fn);
                        images.Add(fn, img);
                    }

                    unsafe
                    {
                        float* refData = inLayer.data() + i * w * h;
                        int nr = img.Height, nc = img.Width;
                        System.Drawing.Imaging.BitmapData bmd = img.LockBits(new Rectangle(0, 0, img.Width, img.Height),
                            System.Drawing.Imaging.ImageLockMode.ReadWrite, img.PixelFormat);
                        IntPtr pt = bmd.Scan0;
                        for (int r = 0; r < nr; ++r)
                        {
                            for (int c = 0; c < nc; ++c)
                            {
                                refData[r * nc + c] = Marshal.ReadByte(pt);
                                pt += 4;
                            }
                        }
                        img.UnlockBits(bmd);

                        float* tarData = targetLayer.data() + classCnt * i;
                        tarData[ndir] = 1;
                    }
                }

                // training
                float accurat = 0;
                snet.training(lr, inLayer, outLayer, targetLayer, ref accurat);
                                
                // calc error
                int accCnt = 0;
                unsafe
                {
                    float* targetData = targetLayer.data();
                    float* outData = outLayer.data();
                    int bsz = (int)batchSz;
                    for (int i = 0; i < bsz; ++i)
                    {
                        float* refOutput = outData + i * classCnt;
                         
                        float maxval = refOutput[0];
                        int maxOutInx = 0;
                        for (int j = 1; j < classCnt; ++j){
                            if (refOutput[j] > maxval){
                                maxval = refOutput[j];
                                maxOutInx = j;
                            }
                        }

                        float* refTarget = targetData + i * classCnt;
                       
                        maxval = refTarget[0];
                        int maxTargInx = 0;
                        for (int j = 1; j < classCnt; ++j){
                            if (refTarget[j] > maxval){
                                maxval = refTarget[j];
                                maxTargInx = j;
                            }
                        }

                        if (maxTargInx == maxOutInx)
                            ++accCnt;
                    }
                }

                accuratSumm += (float)accCnt / batchSz;

                Console.WriteLine(k.ToString() + " accurate " + (accuratSumm / (k + 1)).ToString() + " " +
                    snet.getLastErrorStr());        
            }

            if (snet.saveAllWeightToFile(wpath))
                Console.WriteLine("Save weight ok path: " + wpath);
            else
                Console.WriteLine("Save weight err path: " + wpath);

            Console.ReadKey();
            return;           
        }
    }              
            
}

```


#### CIFAR-10
![](https://github.com/Tyill/skynet/blob/master/example/cifar10/cifar10.png)
```c_sharp

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Runtime.InteropServices;
using System.Drawing;
using System.IO;
using sn = SN_API;

namespace Test
{
    class Program
    {
        static bool loadImage(string imgPath, uint classCnt, List<List<string>> imgName, List<int> imgCntDir)
        {           
            for (int i = 0; i < classCnt; ++i){

                string dir = imgPath + i.ToString() + "/";
                if (!Directory.Exists(dir)) continue;

                imgName.Add(new List<string>());
                string[] files = Directory.GetFiles(dir);
                foreach (string s in files)
                {
                    imgName[i].Add(s);
                }
                imgCntDir.Add(files.Count());
            }
            bool ok = imgCntDir.Count == classCnt;
            foreach (int cnt in imgCntDir)
                if (cnt == 0) ok = false;
            
            return ok;
        }

        static void Main(string[] args)
        {           
            sn.Net snet = new sn.Net();

            string ver = snet.versionLib();
            Console.WriteLine("Version snlib " + ver);
                   
            snet.addNode("Input", new sn.Input(), "C1")
                .addNode("C1", new sn.Convolution(15, -1, sn.calcMode.type.CUDA, sn.batchNormType.type.beforeActive), "C2")
                .addNode("C2", new sn.Convolution(15, 0, sn.calcMode.type.CUDA, sn.batchNormType.type.beforeActive), "P1")
                .addNode("P1", new sn.Pooling(sn.calcMode.type.CUDA), "C3")

                .addNode("C3", new sn.Convolution(25, -1, sn.calcMode.type.CUDA, sn.batchNormType.type.beforeActive), "C4")
                .addNode("C4", new sn.Convolution(25, 0, sn.calcMode.type.CUDA, sn.batchNormType.type.beforeActive), "P2")
                .addNode("P2", new sn.Pooling(sn.calcMode.type.CUDA), "C5")

                .addNode("C5", new sn.Convolution(25, -1, sn.calcMode.type.CUDA, sn.batchNormType.type.beforeActive), "C6")
                .addNode("C6", new sn.Convolution(25, 0, sn.calcMode.type.CUDA, sn.batchNormType.type.beforeActive), "P3")
                .addNode("P3", new sn.Pooling(sn.calcMode.type.CUDA), "FC1")

                .addNode("FC1", new sn.FullyConnected(2048, sn.calcMode.type.CUDA, sn.batchNormType.type.beforeActive), "FC2")
                .addNode("FC2", new sn.FullyConnected(128, sn::calcMode.type.CUDA, sn.batchNormType.type.beforeActive), "FC3")
                .addNode("FC3", new sn.FullyConnected(10, sn::calcMode.type.CUDA, sn.batchNormType.type.beforeActive), "LS")
                .addNode("LS", new sn.LossFunction(sn.lossType.type.softMaxToCrossEntropy), "Output");

            string imgPath = "c://C++//skyNet//example//cifar10//images//";

                      
            uint batchSz = 100, classCnt = 10, w = 32, h = 32, d = 3; float lr = 0.001F;
            List<List<string>> imgName = new List<List<string>>();
            List<int> imgCntDir = new List<int>(10);
            Dictionary<string, Bitmap> images = new Dictionary<string, Bitmap>();

            if (!loadImage(imgPath, classCnt, imgName, imgCntDir))
            {
               Console.WriteLine("Error 'loadImage' path: " + imgPath);
                Console.ReadKey();
                return;
            }

            string wpath = "c:/C++/w.dat";
          //  if (snet.loadAllWeightFromFile(wpath))
           //     Console.WriteLine("Load weight ok path: " + wpath);
           // else
           //     Console.WriteLine("Load weight err path: " + wpath);

          
            sn.Tensor inLayer = new sn.Tensor(new sn.snLSize(w, h, 3, batchSz));
            sn.Tensor targetLayer = new sn.Tensor(new sn.snLSize(classCnt, 1, 1, batchSz));
            sn.Tensor outLayer = new sn.Tensor(new sn.snLSize(classCnt, 1, 1, batchSz));
                  
            float accuratSumm = 0;
            for (int k = 0; k < 1000; ++k){

                targetLayer.reset();
                Random rnd = new Random();

                for (int i = 0; i < batchSz; ++i)
                {

                    // directory                   
                    int ndir = rnd.Next(0, (int)classCnt);
                    while (imgCntDir[ndir] == 0) ndir = rnd.Next(0, (int)classCnt);

                    // image
                    int nimg = rnd.Next(0, imgCntDir[ndir]);

                    // read
                    Bitmap img;
                    string fn = imgName[ndir][nimg];
                    if (images.ContainsKey(fn))
                        img = images[fn];
                    else
                    {
                        img = new Bitmap(fn);
                        images.Add(fn, img);
                    }

                    unsafe
                    {
                        float* refData = inLayer.data() + i * w * h * d;
                        int nr = img.Height, nc = img.Width;
                        System.Drawing.Imaging.BitmapData bmd = img.LockBits(new Rectangle(0, 0, img.Width, img.Height),
                            System.Drawing.Imaging.ImageLockMode.ReadWrite, img.PixelFormat);
                        IntPtr pt = bmd.Scan0;
                        for (int r = 0; r < nr; ++r)
                        {
                            for (int c = 0; c < nc * 3; c += 3)
                            {
                                refData[r * nc + c] = Marshal.ReadByte(pt);
                                refData[r * nc + c + 1] = Marshal.ReadByte(pt + 1);
                                refData[r * nc + c + 2] = Marshal.ReadByte(pt + 2);
                                pt += 3;
                            }
                        }
                        img.UnlockBits(bmd);

                        float* tarData = targetLayer.data() + classCnt * i;
                        tarData[ndir] = 1;
                    }
                }

                // training
                float accurat = 0;
                snet.training(lr, inLayer, outLayer, targetLayer, ref accurat);
                                
                // calc error
                int accCnt = 0;
                unsafe
                {
                    float* targetData = targetLayer.data();
                    float* outData = outLayer.data();
                    int bsz = (int)batchSz;
                    for (int i = 0; i < bsz; ++i)
                    {
                        float* refOutput = outData + i * classCnt;
                         
                        float maxval = refOutput[0];
                        int maxOutInx = 0;
                        for (int j = 1; j < classCnt; ++j){
                            if (refOutput[j] > maxval){
                                maxval = refOutput[j];
                                maxOutInx = j;
                            }
                        }

                        float* refTarget = targetData + i * classCnt;
                       
                        maxval = refTarget[0];
                        int maxTargInx = 0;
                        for (int j = 1; j < classCnt; ++j){
                            if (refTarget[j] > maxval){
                                maxval = refTarget[j];
                                maxTargInx = j;
                            }
                        }

                        if (maxTargInx == maxOutInx)
                            ++accCnt;
                    }
                }

                accuratSumm += (float)accCnt / batchSz;

                Console.WriteLine(k.ToString() + " accurate " + (accuratSumm / (k + 1)).ToString() + " " +
                    snet.getLastErrorStr());        
            }

            if (snet.saveAllWeightToFile(wpath))
                Console.WriteLine("Save weight ok path: " + wpath);
            else
                Console.WriteLine("Save weight err path: " + wpath);

            Console.ReadKey();
            return;           
        }
    }       
}
```


#### UNET-tiny
![](https://github.com/Tyill/skynet/blob/master/example/unet/unet.png)
```cpp

#include <string>
#include <iostream>
#include <sstream>
#include <cstdlib>
#include <map>
#include <filesystem>

#include "../cpp/snNet.h"
#include "../cpp/snTensor.h"
#include "../cpp/snOperator.h"

#include "Lib/OpenCV_3.3.0/opencv2/core/core_c.h"
#include "Lib/OpenCV_3.3.0/opencv2/core/core.hpp"
#include "Lib/OpenCV_3.3.0/opencv2/imgproc/imgproc_c.h"
#include "Lib/OpenCV_3.3.0/opencv2/imgproc/imgproc.hpp"
#include "Lib/OpenCV_3.3.0/opencv2/highgui/highgui_c.h"
#include "Lib/OpenCV_3.3.0/opencv2/highgui/highgui.hpp"

using namespace std;
namespace sn = SN_API;

bool loadImage(string& imgPath, int classCnt, vector<string>& imgName, int& imgCntDir){
      
    namespace fs = std::tr2::sys;

    if (!fs::exists(fs::path(imgPath))) return false;

    fs::directory_iterator it(imgPath); int cnt = 0;
    while (it != fs::directory_iterator()){

        fs::path p = it->path();
        if (fs::is_regular_file(p) && (p.extension() == ".png")){

            imgName.push_back(p.filename());
        }
        ++it;
        ++cnt; if (cnt > 1000) break;
    }

    imgCntDir = cnt;
   
    return true;
}

int main(int argc, char* argv[]){
       
    sn::Net snet;   
 
    snet.addNode("In", sn::Input(), "C1")
        .addNode("C1", sn::Convolution(10, -1, sn::calcMode::CUDA), "C2")
        .addNode("C2", sn::Convolution(10, 0, sn::calcMode::CUDA), "P1 Crop1")
        .addNode("Crop1", sn::Crop(sn::rect(0, 0, 487, 487)), "Rsz1")
        .addNode("Rsz1", sn::Resize(sn::diap(0, 10), sn::diap(0, 10)), "Conc1")
        .addNode("P1", sn::Pooling(sn::calcMode::CUDA), "C3")

        .addNode("C3", sn::Convolution(10, -1, sn::calcMode::CUDA), "C4")
        .addNode("C4", sn::Convolution(10, 0, sn::calcMode::CUDA), "P2 Crop2")
        .addNode("Crop2", sn::Crop(sn::rect(0, 0, 247, 247)), "Rsz2")
        .addNode("Rsz2", sn::Resize(sn::diap(0, 10), sn::diap(0, 10)), "Conc2")
        .addNode("P2", sn::Pooling(sn::calcMode::CUDA), "C5")

        .addNode("C5", sn::Convolution(10, 0, sn::calcMode::CUDA), "C6")
        .addNode("C6", sn::Convolution(10, 0, sn::calcMode::CUDA), "DC1")
        .addNode("DC1", sn::Deconvolution(10, sn::calcMode::CUDA), "Rsz3")
        .addNode("Rsz3", sn::Resize(sn::diap(0, 10), sn::diap(10, 20)), "Conc2")

        .addNode("Conc2", sn::Concat("Rsz2 Rsz3"), "C7")

        .addNode("C7", sn::Convolution(10, 0, sn::calcMode::CUDA), "C8")
        .addNode("C8", sn::Convolution(10, 0, sn::calcMode::CUDA), "DC2")
        .addNode("DC2", sn::Deconvolution(10, sn::calcMode::CUDA), "Rsz4")
        .addNode("Rsz4", sn::Resize(sn::diap(0, 10), sn::diap(10, 20)), "Conc1")

        .addNode("Conc1", sn::Concat("Rsz1 Rsz4"), "C9")

        .addNode("C9", sn::Convolution(10, 0, sn::calcMode::CUDA), "C10");

    sn::Convolution convOut(1, 0, sn::calcMode::CUDA);
    convOut.act = sn::active::sigmoid;
    snet.addNode("C10", convOut, "Output");

    
    string imgPath = "c://C++//skyNet//example//unet//images//";
    string labelPath = "c://C++//skyNet//example//unet//labels//";

    int batchSz = 10, w = 512, h = 512, wo = 483, ho = 483; float lr = 0.001F;
    vector<string> imgName;
    int imgCntDir = 0;
       
    if (!loadImage(imgPath, 1, imgName, imgCntDir)){
        cout << "Error loadImage path: " << imgPath << endl;
        system("pause");
        return -1;
    }

    sn::Tensor inLayer(sn::snLSize(w, h, 1, batchSz));
    sn::Tensor targetLayer(sn::snLSize(wo, ho, 1, batchSz));
    sn::Tensor outLayer(sn::snLSize(wo, ho, 1, batchSz));
       
    size_t sum_metric = 0;
    size_t num_inst = 0;
    float accuratSumm = 0;
    for (int k = 0; k < 1000; ++k){
               
        srand(clock());
                
        for (int i = 0; i < batchSz; ++i){
                       
            // image
            int nimg = rand() % imgCntDir;

            // read
            string nm = imgName[nimg];
            cv::Mat img = cv::imread(imgPath + nm, CV_LOAD_IMAGE_UNCHANGED);

            float* refData = inLayer.data() + i * w * h;
           
            for (size_t r = 0; r < h; ++r){
                uchar* pt = img.ptr<uchar>(r);
                for (size_t c = 0; c < w; c += 1){
                    refData[r * w + c] = pt[c];                   
                }
            } 

            cv::Mat imgLabel = cv::imread(labelPath + nm, CV_LOAD_IMAGE_UNCHANGED);

            cv::resize(imgLabel, imgLabel, cv::Size(wo, ho));

            refData = targetLayer.data() + i * wo * ho;

            for (size_t r = 0; r < ho; ++r){
                uchar* pt = imgLabel.ptr<uchar>(r);
                for (size_t c = 0; c < wo; c += 1){
                    refData[r * wo + c] = pt[c] / 255.;
                }
            }

        }

        // training
        float accurat = 0;
        snet.training(lr,
            inLayer,
            outLayer,
            targetLayer,
            accurat);

        // calc error                     
        accuratSumm += accurat;

        cout << k << " accurate " << accuratSumm / (k + 1) << " " << snet.getLastErrorStr() << endl;        
    }
       
    system("pause");
    return 0;
}
```
