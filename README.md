# Installation (for Windows)
<sub> These instructions will differ for macOS </sub>
1. Make a new folder on your computer named ReverseChatGPT
2. Download [this folder](https://drive.google.com/drive/folders/1a4aq0w3Z25z6zCQW2biimOrmgf101MNH?usp=sharing) (right click user-sim-lora-v6 at the top and click Download)
3. In the zipped user-sim-lora-v6 folder downloaded in the previous step, you should see an uncompressed file folder named user-sim-lora-v6; move this folder out of the zipped folder and into the ReverseChatGPT directory
4. Download index.html, requirements.txt, and server.py from this repository and place them in your ReverseChatGPT directory
5. Open Windows PowerShell and cd to your ReverseChatGPT directory
   1. If your ReverseChatGPT is in your Downloads folder, enter the following commands:
      * `cd Downloads`
      * `cd ReverseChatGPT`
6. Enter the following commands (you will have to edit the fifth command to your own ReverseChatGPT file path):
   * `dir user-sim-lora-v6`
   * `py -m pip install -r requirements.txt`
   * `py -m pip install torch torchvision`
      * This should install PyTorch
   * `py -c "import torch; print(torch.cuda.is_available())"`
      * This should print `True` if your device has an NVIDIA GPU
      * If this prints `False`, your device does not have an NVIDIA GPU, and the LLM will not work
   * `$env:BASE="Qwen/Qwen2.5-7B"`
   * `$env:ADAPTER="C:\YOUR FILE PATH\user-sim-lora-v6"`
   * `py -m uvicorn server:app --host 127.0.0.1 --port 8000`
      * If this gives an error, try installing a different version of PyTorch
7. Open [http://127.0.0.1:8000](http://127.0.0.1:8000) on your web browser
9. A new tab should appear in your browser where you can interact with the Reverse ChatGPT web app
10. When finished, close the tab and type Ctrl + C in PowerShell


[Link to training dataset](https://huggingface.co/datasets/ar852/scraped-chatgpt-conversations) (navigate to Files and versions -> sharegpt_scraped_convs.json)


## Sample Conversation 1
<img width="2860" height="5180" alt="image" src="https://github.com/user-attachments/assets/0d0cea06-455f-4494-a1ef-f77e5a3375be" />

## Sample Conversation 2
<img width="2860" height="4760" alt="image" src="https://github.com/user-attachments/assets/a48bf926-3fac-4540-b489-a42337525642" />
