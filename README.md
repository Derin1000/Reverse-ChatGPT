# Installation (for Windows)
<sub> I do not have any experience with macOS so I'm not sure how these instructions would change </sub>

<sub> yes I'm aware this is a lot of work I really tried to avoid this </sub>
1. Make a new folder on your computer named ReverseChatGPT
2. Download [this folder](https://drive.google.com/drive/folders/1a4aq0w3Z25z6zCQW2biimOrmgf101MNH?usp=sharing) (right click user-sim-lora-v6 at the top and click Download), put it in your ReverseChatGPT directory, and extract it
3. Download index.html, requirements.txt, and server.py from this repository and place them in your ReverseChatGPT directory
4. Open Windows PowerShell and cd to your ReverseChatGPT directory
   1. If your ReverseChatGPT is in your Downloads folder, enter the following commands:
      * `cd Downloads`
      * `cd ReverseChatGPT`
5. Enter the following commands (you will have to edit the fifth command to your own ReverseChatGPT file path):
* `dir user-sim-lora-v6`
* `pip install -r requirements.txt`
* `python -c "import torch; print(torch.cuda.is_available())"`
* `$env:BASE="Qwen/Qwen2.5-7B"`
* `$env:ADAPTER="C:\YOUR FILE PATH\user-sim-lora-v6"`
* `python -m uvicorn server:app --host 127.0.0.1 --port 8000`
7. Hold Ctrl and click where it printed out `http://127.0.0.1:8000`
8. A new tab should appear in your browser where you can interact with the Reverse ChatGPT web app
9. When finished, close the tab and type Ctrl + C in PowerShell

## Sample Conversation 1
<img width="2860" height="5180" alt="image" src="https://github.com/user-attachments/assets/0d0cea06-455f-4494-a1ef-f77e5a3375be" />

## Sample Conversation 2
<img width="2860" height="4760" alt="image" src="https://github.com/user-attachments/assets/a48bf926-3fac-4540-b489-a42337525642" />

[Link to training dataset](https://huggingface.co/datasets/ar852/scraped-chatgpt-conversations) (navigate to Files and versions -> sharegpt_scraped_convs.json)
