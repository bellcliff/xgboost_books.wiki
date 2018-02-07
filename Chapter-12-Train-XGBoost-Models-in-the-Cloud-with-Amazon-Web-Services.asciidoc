# Chapter 12 Train XGBoost Models in the Cloud with Amazon Web Services

The XGBoost library provides an implementation of gradient boosting designed for speed and
performance. It is implemented to make best use of your computing resources, including all CPU
cores and memory. In this tutorial you will discover how you can setup a server on Amazon's
cloud service to quickly and cheaply create very large models. After reading this tutorial you
will know:
- How to setup and congure an Amazon EC2 server instance for use with XGBoost.
- How to conrm the parallel capabilities of XGBoost are working on your server.
- How to transfer data and code to your server and train a very large model.

Let's get started.

# 12.1 Tutorial Overview
The process is quite simple. Below is an overview of the steps we are going to complete in this
tutorial.

~~~
1. Setup Your AWS Account (if needed).
2. Launch Your AWS Instance.
3. Login and Run Your Code.
4. Train an XGBoost Model.
5. Close Your AWS Instance.
~~~

Note, it costs money to use a virtual server instance on Amazon. The cost is very low
for ad hoc model development (e.g. less than one US dollar per hour), which is why this is
so attractive, but it is not free. The server instance runs Linux. It is desirable although not
required that you know how to navigate Linux or a Unix-like environment. We're just running
our Python scripts, so no advanced skills are needed.

# 12.2 Setup Your AWS Account (if needed)

You need an account on Amazon Web Services.

~~~
 1. You can create an account using the Amazon Web Services portal by clicking Sign in
to the Console. From there you can sign in using an existing Amazon account or create a
new account.
Figure 12.1: AWS Sign-in Button

 2. If creating an account, you will need to provide your details as well as a valid credit
card that Amazon can charge. The process is a lot quicker if you are already an Amazon
customer and have your credit card on le.

Note: If you have created a new account, you may have to request to Amazon support in
order to be approved to use larger (non-free) server instance in the rest of this tutorial.
~~~

# 12.3 Launch Your Server Instance

Now that you have an AWS account, you want to launch an EC2 virtual server instance on
which you can run XGBoost. Launching an instance is as easy as selecting the image to load
and starting the virtual server. We will use an existing Fedora Linux image and install Python
and XGBoost manually.

~~~
 1. Login to your AWS console if you have not already1.
Figure 12.2: AWS Console
 2. Click on EC2 for launching a new virtual server.
 3. Select N. California from the drop-down in the top right hand corner. This is important
otherwise you may not be able to nd the image (called an AMI) that we plan to use.
Figure 12.3: Select N California
 4. Click the Launch Instance button.
 5. Click Community AMIs. An AMI is an Amazon Machine Image. It is a frozen instance
of a server that you can select and instantiate on a new virtual server.

Figure 12.4: Community AMIs
 6. Enter AMI: ami-02d09662 in the Search community AMIs search box and press enter.

You should be presented with a single result.
This is an image for a base installation of Fedora Linux version 242. A very easy to use
Linux distribution.

Figure 12.5: Select the c3.8xlarge Instance Type

 9. Click Review and Launch to nalize the conguration of your server instance.
You will see a warning like Your instance conguration is not eligible for the free usage tier.
This is just indicating that you will be charged for your time on this server. We know this,
ignore this warning.
Figure 12.6: Warning Message That You Will be Charged.
 10. Click the Launch button.
 11. Select your SSH key pair.
{ If you have a key pair because you have used EC2 before, select Choose an existing
key pair and choose your key pair from the list. Then check I acknowledge....
{ If you do not have a key pair, select the option Create a new key pair and enter a
Key pair name such as xgboost-keypair. Click the Download Key Pair button.
 12. Open a Terminal and change directory to where you downloaded your key pair.
 13. If you have not already done so, restrict the access permissions on your key pair le.

This is required as part of the SSH access to your server. For example, on your console
you can type:
cd Downloads
chmod 600 xgboost-keypair.pem
Listing 12.1: Set Permissions on Your SSH Keys.

 14. Click Launch Instances.
Note: If this is your rst time using AWS, Amazon may have to validate your request and
this could take up to 2 hours (often just a few minutes).

 15. Click View Instances to review the status of your instance.
Figure 12.7: Review Your Running Instance and Note its IP Address.
Your server is now running and ready for you to log in.
~~~

# 12.4 Login and Congure

Now that you have launched your server instance, it is time to login and congure it for use.
You will need to congure your server each time you launch it. Therefore, it is a good idea to
batch all work so you can make good use of your congured server. Conguring the server will
not take long, perhaps 10 minutes total.
12.4. Login and Congure 70

~~~
 1. Click View Instances in your Amazon EC2 console if you have not already.
 2. Copy Public IP (down the bottom of the screen in Description) to clipboard.
In this example my IP address is 52.53.185.166.
Do not use this IP address, your IP address will be dierent.
 3. Open a Terminal and change directory to where you downloaded your key pair. Login
to your server using SSH, for example you can type:
ssh -i xgboost-keypair.pem fedora@52.53.185.166
Listing 12.2: Log Into Your Server Using SSH from the Command Line.
 4. You may be prompted with a warning the rst time you log into your server instance.
~~~

You can ignore this warning, just type yes and press enter.
You are now logged into your server. Double check the number of CPU cores on your
instance, by typing:

~~~
cat /proc/cpuinfo | grep processor | wc -l
Listing 12.3: Check the Number of Available CPU Cores.
You should see:
Listing 12.4: Sample Output from Checking the Number of Available CPU Cores.
~~~

# 12.4.1 Install Supporting Packages

The rst step is to install all of the packages to support XGBoost. This includes GCC, Python
and the SciPy stack. We will use the Fedora package manager dnf (the new yum). This is a
single line:

~~~
sudo dnf install gcc gcc-c++ make git unzip python python2-numpy python2-scipy
python2-scikit-learn python2-pandas python2-matplotlib
Listing 12.5: Install Packages Required for XGBoost.

Type y and press Enter when prompted to conrm the packages to install. This will take
a few minutes to download and install all of the required packages. Once completed, we can
conrm the environment was installed successfully.
Check GCC
Type:
gcc --version
Listing 12.6: Print the GCC Version.

You should see:
gcc (GCC) 6.1.1 20160621 (Red Hat 6.1.1-3)
Copyright (C) 2016 Free Software Foundation, Inc.

This is free software; see the source for copying conditions. There is NO
warranty; not even for MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
Listing 12.7: Sample Output From Printing the GCC Version.

Check Python
Type:
python --version
Listing 12.8: Print the Python Version.
You should see:
Python 2.7.12
Listing 12.9: Sample Output From Printing the Python Version.

Check SciPy
Type:
python -c "import scipy;print(scipy.__version__)"
python -c "import numpy;print(numpy.__version__)"
python -c "import pandas;print(pandas.__version__)"
python -c "import sklearn;print(sklearn.__version__)"
Listing 12.10: Print the SciPy Stack Versions.

You should see:
0.16.1
1.11.0
0.18.0
0.17.1
Listing 12.11: Sample Output From Printing the SciPy Stack Versions.

Note: If any of these checks failed, stop and correct any errors. You must have a complete
working environment before moving on.
We are now ready to install XGBoost.
~~~




# 12.4.2 Build and Install XGBoost

The installation instructions for XGBoost are complete and we can follow them directly3. First
we need to download the project on the server.

~~~
git clone --recursive https://github.com/dmlc/xgboost
cd xgboost
Listing 12.12: Download the XGBoost Project.

Next we need to compile it. The -j argument can be used to specify the number of cores to
expect. We can set this to 32 for the 32 cores on our AWS instance. If you chose dierent AWS
hardware, you can set this appropriately.

make -j32
Listing 12.13: Compile the XGBoost Project.

The XGBoost project should build successfully (e.g. no errors). We are now ready to install
the Python version of the library.

cd python-package
sudo python setup.py install
Listing 12.14: Install the Python XGBoost Wrappers.

That is it. We can conrm the installation was successful by typing:
python -c "import xgboost;print(xgboost.__version__)"
Listing 12.15: Print the XGBoost Version.

This should print something like:
0.4
Listing 12.16: Sample Output From Printing the XGBoost Version.
~~~

# 12.5 Train an XGBoost Model

Let's test out your large AWS instance by running XGBoost with a lot of cores. In this tutorial
we will use the Otto Group Product Classication Challenge dataset (see Section 11.1). Create
a new directory called work/ on your workstation. You can download the training dataset
train.csv.zip from the Data page4 and place it in your work/ directory on your workstation.
We will evaluate the time taken to train an XGBoost on this dataset using dierent numbers
of cores. We will try 1 core, half the cores 16 and all of the 32 cores. We can specify the number
of cores used by the XGBoost algorithm by setting the nthread parameter in the XGBClassier
class (the scikit-learn wrapper for XGBoost). The complete example is listed below. Save it in a
le with the name work/script.py. Now, we can copy your work/ directory with the data and
script to your AWS server. From your workstation in the current directory where the work/
directory is located, type:

~~~
scp -r -i xgboost-keypair.pem work fedora@52.53.185.166:/home/fedora/
Listing 12.17: Copy the work Directory to your Server.

Of course, you will need to use your key le and the IP address of your server. This will
create a new work/ directory in your home directory on your server. Log back onto your server
instance (if needed):

ssh -i xgboost-keypair.pem fedora@52.53.185.166
Listing 12.18: Log Into Your Server With SSH.

Change directory to your work directory and unzip the training data.
cd work
unzip ./train.csv.data
Listing 12.19: Unzip The Otto Dataset.

Now we can run the script and train our XGBoost models and calculate how long it takes
using dierent numbers of cores:

python script.py
Listing 12.20: Run the Python Script on the Server.
You should see output like:
(1, 84.26896095275879)
(16, 6.597043037414551)
(32, 7.6703619956970215)
Listing 12.21: Output of Evaluating Training Time With Dierent Numbers of Threads.

~~~

You can see little dierence between 16 and 32 cores. I believe the reason for this is that
AWS is giving access to 16 physical cores with hyperthreading, oering an additional virtual
cores. Nevertheless, building a large XGBoost model in 7 seconds is great. You can use this as
a template for your copying your own data and scripts to your AWS instance. A good tip is to
run your scripts as a background process and forward any output to a le. This is just in case
your connection to the server is interrupted or you want to close it down and let the server run
your code all night. You can run your code as a background process and redirect output to a
le by typing:

~~~
nohup python script.py >script.py.out 2>&1 &
Listing 12.22: Example of Running a Python Script as a Background Process.

Now that we are done, we can shut down the AWS instance.

~~~

# 12.6 Close Your AWS Instance

When you are nished with your work you must close your instance. Remember you are charged
by the amount of time that you use the instance. It is cheap, but you do not want to leave an
instance on if you are not using it.

~~~
 1. Log out of your instance at the terminal, for example you can type: exit
 2. Log in to your AWS account with your web browser.
 3. Click EC2.
 4. Click Instances from the left-hand side menu.
 5. Select your running instance from the list (it may already be selected if you only have
one running instance).
 6. Click the Actions button and select Instance State and choose Terminate. Conrm
that you want to terminate your running instance.
~~~

It may take a number of seconds for the instance to close and to be removed from your list
of instances. That's it.

# 12.7 Summary
In this tutorial you discovered how to train large XGBoost models on Amazon cloud infrastructure.
Specically, you learned:

~~~
 How to start and congure a Linux server instance on Amazon EC2 for XGBoost.
 How to install all of the required software needed to run the XGBoost library in Python.
 How to transfer data and code to your server and train a large model making use of all of
the cores on the server.
~~~

This concludes Part III of this book. Next, in Part IV you will discover how to congure
gradient boosting models and tune the hyperparameters, starting with an introduction to
common conguration heuristics