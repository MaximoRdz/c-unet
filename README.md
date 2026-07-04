# C and Pytorch -> UNet

## Project Idea
1. create my own UNet implementation in PyTorch
2. train the model in Pytorch
3. export the weights
4. create the same UNet architecture in C
5. import the wrights
6. implement unet forward in C
7. run UNet inferences directly on C!!
8. performance comparisson C vs python inferences



## TODO:
- [ ] learn how conv2d works -> padding, strides, etc 
- [ ] learn how autograd works -> DAG (direct acyclic graphs) and gradient computation
- [ ] learn how loss function and optimizer work


## References:
1. https://distill.pub/2016/deconv-checkerboard/


## Data Availability
```
    @article{fateh2025brisc,
      title={Brisc: Annotated dataset for brain tumor segmentation and classification with swin-hafnet},
      author={Fateh, Amirreza and Rezvani, Yasin and Moayedi, Sara and Rezvani, Sadjad and Fateh, Fatemeh and Fateh, Mansoor and Abolghasemi, Vahid},
      journal={arXiv preprint arXiv:2506.14318},
      year={2025}
    }
```
```
    Isensee, F., Jaeger, P. F., Kohl, S. A., Petersen, J., & Maier-Hein, K. H. (2021).
    nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.
    Nature Methods, 18(2), 203-211.
```
 unet: https://arxiv.org/abs/1505.04597
