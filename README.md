# Setup Guide for Ticket Routing System

## Requirements
Applications required:
- Docker Desktop

Space requirements:
- 3GB

## Create Ollama volume (One-time setup)

Create the model volume:

```docker
docker volume create homework7_ollama
```

Start the container:

```docker
docker run -d --name homework7-ollama -p 8003:11434 -v homework7_ollama:/root/.ollama ollama/ollama:0.34.1
```

Download the Model:

```docker
docker exec homework7-ollama ollama pull qwen2.5:1.5b-instruct-q4_K_M
```

Testing the container:
Enter http://localhost:8003/api/version in your browser to confirm whether the API is reachable and http://localhost:8003/api/tags to confirm the response contains qwen2.5:1.5b-instruct-q4_K_M.

http://localhost:8003/api/version should show the below if successful.

```
{"version":"0.34.1"}
```

## Run the Ticket Routing System
Stop the running Ollama container first.

Check the container ID of the running Ollama container.
```docker
docker ps
```

Stop the Ollama container.
```docker
docker stop <container_id>
```

Build all services and run them in background.
```docker
docker compose up -d --build
```

## Testing the application
The application will run on `http://localhost:8000`.

## Disclaimer
The output of the model is very dependent on the dataset and documents embedded into the vector store.  

The dataset used to train the model is [IT Support Ticket Data](https://www.kaggle.com/datasets/parthpatil256/it-support-ticket-data).

The accuracy of the model for normal tickets is still a work in progress.