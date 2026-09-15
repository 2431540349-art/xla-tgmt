# SIGN.AI: Nhận diện và Dịch Ngôn ngữ Ký hiệu <img src="https://media.giphy.com/media/hvRJCLFzcasrR4ia7z/giphy.gif" width="3%"></a>
<br />
<p align="center">
  <img src="docs/logo2.png" width="150">
  <br />
  <br /></p><hr>
Sign.AI là ứng dụng nhận diện và dịch ngôn ngữ ký hiệu được xây dựng trên nền tảng MediaPipe Framework; ứng dụng sử dụng công nghệ Thị giác Máy tính (Computer Vision) để phát hiện các ký hiệu tay từ thiết bị quay video của người dùng. Sign.AI hoạt động với độ chính xác cao và có khả năng tự động sửa lỗi từ cũng như hoàn thiện câu nhờ tích hợp GingerIT. Ngoài ra, Sign.AI còn hỗ trợ dịch kết quả nhận diện sang tiếng Hindi thông qua thư viện argostranslate.

### Tính năng:
* Phát hiện và theo dõi bàn tay theo thời gian thực sử dụng MediaPipe.
* Nhận diện cử chỉ tay bằng mô hình TensorFlow đã được huấn luyện.
* Giao diện người dùng trực quan hóa quá trình phát hiện bàn tay và các cử chỉ được nhận diện.
* Xây dựng và hoàn thiện câu sử dụng NLP (Xử lý Ngôn ngữ Tự nhiên).
* Kết quả dịch sang tiếng Hindi và tiếng Anh.

## Yêu cầu và Cài đặt
### YÊU CẦU PHẦN CỨNG:

• Bộ vi xử lý (CPU): Core i3  
• Ổ cứng: 50GB 
• RAM: 8 GB 

### SOFTWARE REQUIREMENTS:  

• Operating system: Windows 10  
• Coding Language: Python  
• Platform: Jupiter Notebook, Pycharm IDE, VSCode

``` 
python -m venv env
.\env\Scripts\Activate.ps1
pip install -r requirements.txt --use-deprecated=legacy-resolver
cd SignAI
python app.py

```
## Structure:
```bash    
SignAI
├── functions
│   └── functions.py
├── images
│   ├── logo.png
│   ├── signs.png
│   ├── signstpb.png
│   └── signstpw.png
├── model
│   ├── keypoint_classifier
│   │   ├── keypoint.csv
│   │   ├── keypoint_classifier.hdf5
│   │   ├── keypoint_classifier.py
│   │   ├── keypoint_classifier.tflite
│   │   └── keypoint_classifier_label.csv
│   └── __init__.py
├── SignAI Project Report.pdf
├── app.py
├── environment.yml
├── keypoint_classification.ipynb
├── requirements.txt
├── docs
│   ├── GUI.png
│   ├── logo.png
│   ├── logo2.png
│   ├── signs.png
│   ├── signstpb.png
│   └── signstpw.png
├── LICENSE
└── README.md
```
## GUI:

<p align="center">
  <img src="docs/GUI.png" width="900">
  <br />
  <br /></p>

# Contact

<a href="https://www.buymeacoffee.com/kartik11721" target="_blank"><img src="https://www.buymeacoffee.com/assets/img/custom_images/orange_img.png" alt="Buy Me A Coffee" style="height: 41px !important;width: 174px !important;box-shadow: 0px 3px 2px 0px rgba(190, 190, 190, 0.5) !important;-webkit-box-shadow: 0px 3px 2px 0px rgba(190, 190, 190, 0.5) !important;" ></a>
