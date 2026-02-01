# STSAtt and SD-STSAtt


## Code
:herb: **The code of STSAtt and SD-STSAtt against SiamBAN is released!!**
- You should put the datasets into ```pysot/testing_dataset``` folder.
- Please download the pretrained model and set the environments of SiamBAN.
- See [SiamBAN](https://github.com/hqucv/siamban) for more details.

Test the attack performance on OTB100 dataset, please use the following command.
```
cd pysot/experiments/siamrpn_r50_l234_dwxcorr
cd experiments/siamban_r50_l234
python -u ../../tools/test.py 	\
	--snapshot model.pth 	\ # model path
	--dataset OTB100 	\ # dataset name
	--config config.yaml	  # config file

For the adversarial attack of other datasets, you should change the dataset name as mentioned above.


Thank you :)

## Reference
We also choose three representative trackers, DaSiamRPN, SiamRPN++ and TransT. 
The original code of these trackers are list as follows:
-DaSiamRPN: https://github.com/foolwood/DaSiamRPN
- SiamRPN++: https://github.com/STVIR/pysot
-TransT: https://github.com/chenxin-dlut/TransT

Thanks for their wonderful works!

## License
Licensed under an MIT license.
