<?php

namespace App\Http\Controllers;

use Illuminate\Http\Request;

class FlightController extends Controller
{
    public function index()
    {
        return view('home', ['prediction' => null]);
    }

    public function predict(Request $request)
    {
        $source = $request->input('source');
        $destination = $request->input('destination');

        $predictedFare = rand(100, 500);

        return view('home', [
            'prediction' => "Predicted fare from $source to $destination is RM$predictedFare"
        ]);
    }
}
