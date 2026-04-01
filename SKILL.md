### Latent Space Analysis of pMF 

The goal of this skill is to devise a procedure to do latent space analysis of the pixelmeanflow model. There will be multiple parts to this analysis. These parts can be thought of as subskills. 


#### Subskill 1: Extracting the latent space representations
Given an input image, this subskill involves extracting the latent space vector (noise vector) for this image that when used as initialization for the meanflow model returns the same image as the input. This it to be done by initializing a random noise as input, and then optimizing this noise vector to minimize the difference between the output of the meanflow model and the input image. Use Adam optimizer for this optimization process. Keep the meanflow model frozen during this process. Run the process for around 100 iterations. 

#### Subskill 2: Obtaining directions between classes in latent space 
Using Subskill 1, the idea is to then random sample images from the model at a given class id, and then extract the latent space representations for these images. Then, we can compute the mean latent space vector for each class by averaging the latent space vectors of the sampled images from that class. Finally, we can compute the direction between two classes in the latent space by taking the difference between their mean latent space vectors. Use around 100 images per class. Look at the pmf.py or evaluate.py to see how class ids are specified. 


#### Subskill 3: Interpolating images in latent space
Using the directions obtained in Subskill 2, we can perform interpolation in the latent space between two classes. This involves taking a latent space vector from one class and adding a scaled version of the direction vector to it. By varying the scale factor, we can generate a series of latent space vectors that transition from one class to another. We can then pass these interpolated latent space vectors through the meanflow model to generate the corresponding images and observe how the visual features change as we move from one class to another, and then save the intermediate interpolated images to an output folder for visualization. 

