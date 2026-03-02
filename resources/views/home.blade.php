<!DOCTYPE html>
<html>
<head>
    <title>Flight Fare Prediction</title>
</head>
<body>
    <h1>Flight Fare Prediction Home</h1>

    @if(isset($prediction) && $prediction)
        <p>{{ $prediction }}</p>
    @endif

    <form method="POST" action="/predict">
        @csrf
        <input type="text" name="source" placeholder="Source">
        <input type="text" name="destination" placeholder="Destination">
        <button type="submit">Predict Fare</button>
    </form>
</body>
</html>