<?php

use Illuminate\Support\Facades\Route;
use App\Http\Controllers\FlightController;
use App\Http\Controllers\AuthController; // <- make sure you import this

// Home page
Route::get('/', [FlightController::class, 'index']);

// Predict action
Route::post('/predict', [FlightController::class, 'predict']);

// Debug route to check if server is alive
Route::get('/healthz', function() { 
    return 'OK'; 
});

// Google login routes
Route::get('/auth/google', [AuthController::class, 'redirectToGoogle']);
Route::get('/auth/google/callback', [AuthController::class, 'handleGoogleCallback']);