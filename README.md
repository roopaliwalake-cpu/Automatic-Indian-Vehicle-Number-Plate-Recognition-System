# Indian Vehicle Number Plate Recognition

This project keeps the same Flask UI and MySQL database used by the existing folder.

## Run

```powershell
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.

## Database

Use the same database name from the app: `numberplate_db`.

```powershell
mysql -u root -p < database_schema.sql
```

The app still uses:

- host: `localhost`
- user: `root`
- password: `Root@123`
- database: `numberplate_db`

## Recognition

Upload recognition uses:

1. `runs/detect/train2/weights/best.pt` if your trained YOLO plate model exists.
2. OpenCV plate-region detection as a fallback.
3. EasyOCR for reading text.
4. Indian plate validation before showing any result.

Manual search accepts only Indian number plate formats such as:

- `KA01AB1234`
- `KA05MJ431`
- `DL8CAF5032`
- `22BH1234AA`

Invalid values display `Plate Not Found`.
